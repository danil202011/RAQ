"""
Retrains ONLY RAQ inside the exact same End-to-End SEANet Raw-Waveform Codec on RTX 3060,
saving the BEST validation checkpoint (fixing the Ep 20-25 divergence) and updating
waveform_benchmark_summary.csv + samples_wav/RAQ_*.wav.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn

from run_waveform_codec_bench_gpu import (
    HOP,
    OUT_DIR,
    SAMPLE_OUT,
    SR,
    WAV_ROOT,
    MultiResPerceptualLoss,
    WaveformCodec,
    compute_lm_perplexity,
    si_sdr,
    to_mono_16k,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Retraining ONLY RAQ (Best-Checkpoint) on {device} ===", flush=True)

    manifest = json.loads((WAV_ROOT / "manifest.json").read_text(encoding="utf8"))
    by_dom = {"librispeech": [], "Nsynth-test": [], "esc50": []}
    for entry in manifest["files"]:
        dom = Path(entry["file"]).parts[0]
        pcm, sr = sf.read(WAV_ROOT / entry["file"], always_2d=True)
        w = to_mono_16k(pcm[:, 0], sr)
        if len(w) >= 16000:
            by_dom[dom].append((entry["file"], w))

    train_wavs, test_wavs = [], []
    for dom, items in by_dom.items():
        n_tr = int(len(items) * 0.75)
        train_wavs.extend([(dom, f, w) for f, w in items[:n_tr]])
        test_wavs.extend([(dom, f, w) for f, w in items[n_tr:]])

    loss_fn = MultiResPerceptualLoss(device)
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    seg_len = 16000
    steps_per_epoch = 60
    epochs = 20
    t0 = time.perf_counter()

    model = WaveformCodec(kind="RAQ", base_ch=24).to(device)
    with torch.no_grad():
        init_batch = []
        for _, _, w in train_wavs[:64]:
            st = rng.integers(0, max(1, len(w) - seg_len + 1))
            init_batch.append(w[st : st + seg_len])
        wb = torch.from_numpy(np.stack(init_batch, axis=0)).unsqueeze(1).to(device)
        z0 = model.encoder(wb).cpu().numpy()
        model.quant.geometric_init([z0[i] for i in range(len(z0))], seed=42)

    # Validation subset (16 fixed 1s clips from train tail) for best-checkpoint selection
    val_clips = []
    for _, _, w in train_wavs[-16:]:
        val_clips.append(w[:seg_len])
    val_wb = torch.from_numpy(np.stack(val_clips, axis=0)).unsqueeze(1).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.5, 0.9), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
    usage_ema = torch.full((256,), 1.0 / 256.0, device=device)

    best_val_mel = float("inf")
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        for _ in range(steps_per_epoch):
            batch_w = []
            for _b in range(16):
                _, _, w = train_wavs[rng.integers(len(train_wavs) - 16)]
                st = rng.integers(0, max(1, len(w) - seg_len + 1))
                batch_w.append(w[st : st + seg_len])
            wb = torch.from_numpy(np.stack(batch_w, axis=0)).unsqueeze(1).to(device)

            sub = torch.zeros(256, device=device)
            sub[1:] = 0.12 * torch.log(((1.0 / 255.0) / usage_ema[1:].clamp_min(1e-5)).clamp(0.15, 8.0))

            wh, ids, aux = model(wb, dual_subsidy=sub)
            loss = loss_fn(wh.squeeze(1), wb.squeeze(1)) + aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                act = ids[ids > 0]
                if len(act) > 0:
                    cnt = torch.bincount(act, minlength=256).float()
                    usage_ema[1:] = 0.92 * usage_ema[1:] + 0.08 * (cnt[1:] / cnt[1:].sum().clamp_min(1.0))
        sched.step()

        model.eval()
        with torch.no_grad():
            vh, _ = model.encode_decode_wav(val_wb)
            vmel = loss_fn.mel_loss(vh.squeeze(1), val_wb.squeeze(1)).item()
        if vmel < best_val_mel:
            best_val_mel = vmel
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 4 == 0 or ep == epochs:
            print(f"  [RAQ-Best] Ep {ep:02d}/{epochs:02d} | val_mel={vmel:.4f} (best={best_val_mel:.4f}) | {time.perf_counter()-t0:.1f}s", flush=True)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    torch.save(model.state_dict(), OUT_DIR / "RAQ_seanet.pt")

    train_tok_seqs = []
    for _, _, w in train_wavs[:120]:
        L = (len(w) // HOP) * HOP
        wt = torch.from_numpy(w[:L]).view(1, 1, L).to(device)
        _, ids_np = model.encode_decode_wav(wt)
        train_tok_seqs.append(ids_np[0])

    mel_l, stft_l, sisdr_l, mel_drop_l = [], [], [], []
    hist = np.zeros(256, dtype=np.int64)
    test_tok_seqs = []
    rng_drop = np.random.default_rng(123)
    listen_idx = [0, 25, 50]

    for idx, (dom, fname, w) in enumerate(test_wavs):
        L = (len(w) // HOP) * HOP
        w_ref = w[:L]
        wt = torch.from_numpy(w_ref).view(1, 1, L).to(device)
        wh, ids_np = model.encode_decode_wav(wt)
        wh_drop, _ = model.encode_decode_wav(wt, drop_rate=0.15, rng=rng_drop)

        mel_l.append(loss_fn.mel_loss(wh.squeeze(1), wt.squeeze(1)).item())
        stft_l.append(loss_fn.stft_loss(wh.squeeze(1), wt.squeeze(1)).item())
        mel_drop_l.append(loss_fn.mel_loss(wh_drop.squeeze(1), wt.squeeze(1)).item())
        w_est = wh.squeeze().cpu().numpy()
        sisdr_l.append(si_sdr(w_ref, w_est))
        hist += np.bincount(ids_np[0], minlength=256)
        test_tok_seqs.append(ids_np[0])

        if idx in listen_idx:
            sf.write(SAMPLE_OUT / f"RAQ_{dom}.wav", np.clip(w_est, -1.0, 1.0), SR)

    used = int((hist > 0).sum())
    pm = hist[hist > 0] / hist.sum()
    ent = float(-np.sum(pm * np.log2(pm)))
    ppl = float(2.0 ** ent)
    lm_ppl = compute_lm_perplexity(train_tok_seqs, test_tok_seqs, device)

    row = {
        "method": "RAQ",
        "mel_loss": round(float(np.mean(mel_l)), 4),
        "stft_loss": round(float(np.mean(stft_l)), 4),
        "si_sdr_db": round(float(np.mean(sisdr_l)), 2),
        "packet_loss15_mel": round(float(np.mean(mel_drop_l)), 4),
        "util_pct": round(100.0 * used / 256.0, 1),
        "perplexity": round(ppl, 1),
        "entropy_bits": round(ent, 3),
        "lm_ppl": lm_ppl,
        "train_sec": round(time.perf_counter() - t0, 1),
    }
    csv_p = OUT_DIR / "waveform_benchmark_summary.csv"
    df = pd.read_csv(csv_p)
    df = df[df["method"] != "RAQ"]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True).sort_values("mel_loss")
    df.to_csv(csv_p, index=False)
    print("\n=== UPDATED END-TO-END RAW-WAVEFORM SEANET BENCHMARK (400 bit/s, 16 kHz) ===", flush=True)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
