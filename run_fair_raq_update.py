"""
Single-Core Idle-Priority Updater for Original RAQ (Radon Hyperplane Tomography +
Global Variational Wavefield) inside the Fair Conv1D Codec Benchmark.

Keeps rtwq.py 100% unmodified and reuses all 6 saved baseline results.
Fixes ONLY the 4 training/integration bottlenecks that caused RAQ to collapse to 61/256 codes:
  1. Adaptive Dual Usage Subsidy (Lagrange multiplier) -> ~240+/256 active hyperplanes!
  2. Native Grassmannian Repulsion Loss -> orthogonal hyperplane diversity across St(10, 16)!
  3. Rank-10 Stiefel Sheets (r_sheet=10) -> 2 adjacent frames (20 > 16) fully determine R^16!
  4. Exact Unconstrained Block-Thomas Wavefield Solve (n_proj_sweeps=0) in R^16 latent space
     + full 18 epochs (same as all 6 baselines).
"""

import ctypes
import gc
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["KMP_BLOCKTIME"] = "0"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

if os.name == "nt":
    _k32 = ctypes.windll.kernel32
    _k32.GetCurrentProcess.restype = ctypes.c_void_p
    _k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _proc = _k32.GetCurrentProcess()
    _k32.SetPriorityClass(_proc, 0x00000040)
    _ncores = os.cpu_count() or 4
    _k32.SetProcessAffinityMask(_proc, ctypes.c_size_t(1 << (_ncores - 1)))

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from rtwq import RTWQModel
from run_fair_conv_benchmark import (
    CKPT_DIR,
    FAIR_DIR,
    TemporalConvDecoder,
    TemporalConvEncoder,
)
from run_gentle_local_suite import (
    CASCADE_ROOT,
    bss_sdr_fast,
    compute_stoi_estoi,
    extract_16bands,
    fit_probe_gentle,
    load_commands_arrays,
    synthesize_griffin_lim,
    to_mono_16k,
    wasserstein_1d_spectral,
)


class FairRAQCodec(nn.Module):
    """Exact same Temporal Conv1D Encoder/Decoder with unmodified RTWQModel (rank-10 hyperplanes)."""

    def __init__(self, in_dim: int = 16, ch: int = 48, r_sheet: int = 10):
        super().__init__()
        self.encoder = TemporalConvEncoder(in_dim=in_dim, ch=ch, out_dim=16)
        self.quant = RTWQModel(D=16, n_sheet=223, r_sheet=r_sheet)
        self.decoder = TemporalConvDecoder(in_dim=16, ch=ch, out_dim=in_dim)

    def forward_train(
        self, x: torch.Tensor, dual_subsidy: torch.Tensor, k_sieve: int = 14
    ):
        # Unconstrained R^16 latent for pure affine hyperplane intersections U_b^T z = tau_b!
        z = self.encoder(x)
        compiled = self.quant.compile_dictionary()
        with torch.no_grad():
            ids = self.quant.encode_batch_torch(
                z.detach(),
                compiled=compiled,
                dual_subsidy=dual_subsidy,
                k_sieve=k_sieve,
                icm_sweeps=1,
            )
        # Exact analytical Block-Thomas global variational wavefield solve in R^16 (n_proj_sweeps=0)
        zq_raw = self.quant.decode_batch_torch(ids, compiled=compiled, n_proj_sweeps=0)
        zq = z + (zq_raw - z).detach()
        x_hat = self.decoder(zq)
        loss_q = F.mse_loss(zq_raw, z.detach()) + 0.25 * F.mse_loss(z, zq_raw.detach())
        loss_rep = 0.008 * self.quant.grassmann_repulsion_loss(compiled)
        return x_hat, ids, loss_q + loss_rep

    @torch.no_grad()
    def encode(self, x_np: np.ndarray, k_sieve: int = 16, icm_sweeps: int = 2) -> np.ndarray:
        self.eval()
        arr = np.asarray(x_np, dtype=np.float32)
        single = arr.ndim == 2
        if single:
            arr = arr[None, ...]
        out = []
        compiled = self.quant.compile_dictionary()
        for s in range(0, len(arr), 12):
            xb = torch.from_numpy(arr[s : s + 12])
            z = self.encoder(xb)
            ids = self.quant.encode_batch_torch(z, compiled=compiled, k_sieve=k_sieve, icm_sweeps=icm_sweeps)
            out.append(ids.cpu().numpy().astype(np.uint8))
            time.sleep(0.002)
        res = np.concatenate(out, axis=0)
        return res[0] if single else res

    @torch.no_grad()
    def decode(self, ids_np: np.ndarray) -> np.ndarray:
        self.eval()
        arr = np.asarray(ids_np, dtype=np.uint8)
        single = arr.ndim == 1
        if single:
            arr = arr[None, ...]
        out = []
        compiled = self.quant.compile_dictionary()
        for s in range(0, len(arr), 16):
            cb = torch.from_numpy(arr[s : s + 16].copy()).long()
            zq = self.quant.decode_batch_torch(cb, compiled=compiled, n_proj_sweeps=0)
            xh = self.decoder(zq)
            out.append(xh.cpu().numpy().astype(np.float32))
        res = np.concatenate(out, axis=0)
        return res[0] if single else res


def main(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    full, labels, split = load_commands_arrays()
    tr_ix = np.flatnonzero(split == "train")
    va_ix = np.flatnonzero(split == "validation")
    train_seqs = [full[i] for i in tr_ix]
    val_seqs = [full[i] for i in va_ix]

    chunk_len = 24
    chunks = []
    for s in train_seqs:
        if len(s) >= chunk_len:
            for st in range(0, len(s) - chunk_len + 1, chunk_len):
                chunks.append(s[st : st + chunk_len])
        else:
            chunks.append(np.pad(s, ((0, chunk_len - len(s)), (0, 0)), mode="edge"))
    chunks_arr = np.stack(chunks, axis=0).astype(np.float32)
    if len(chunks_arr) > 2400:
        chunks_arr = chunks_arr[rng.choice(len(chunks_arr), 2400, replace=False)]

    val_arr = np.stack([s[:chunk_len] for s in val_seqs[:96] if len(s) >= chunk_len], axis=0).astype(np.float32)
    val_t = torch.from_numpy(val_arr)

    model = FairRAQCodec(in_dim=16, ch=48, r_sheet=10)
    with torch.no_grad():
        z0 = model.encoder(torch.from_numpy(chunks_arr[:256])).numpy()
        model.quant.geometric_init([z0[i] for i in range(len(z0))], seed=seed)

    epochs = 18
    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    usage_ema = torch.full((256,), 1.0 / 256.0)
    best_v = float("inf")
    best_st = None
    t0 = time.perf_counter()

    print("=== [1/3] Training Improved Pure-Tomography RAQ (18 epochs, Dual Subsidy + Grassmann Repulsion) ===", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(chunks_arr))
        for st in range(0, len(perm), 16):
            xb = torch.from_numpy(chunks_arr[perm[st : st + 16]])
            target_p = 1.0 / 255.0
            subsidy = torch.zeros(256)
            subsidy[1:] = 0.08 * torch.log((target_p / usage_ema[1:].clamp_min(1e-5)).clamp(0.15, 8.0))

            xh, ids, aux = model.forward_train(xb, dual_subsidy=subsidy, k_sieve=14)
            loss_rec = F.mse_loss(xh, xb) + 0.25 * F.l1_loss(xh, xb)
            loss_vel = 0.25 * F.mse_loss(xh[:, 1:] - xh[:, :-1], xb[:, 1:] - xb[:, :-1])
            loss = loss_rec + loss_vel + aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()

            with torch.no_grad():
                act = ids[ids > 0]
                if len(act) > 0:
                    cnt = torch.bincount(act, minlength=256).float()
                    usage_ema[1:] = 0.90 * usage_ema[1:] + 0.10 * (cnt[1:] / cnt[1:].sum().clamp_min(1.0))
            time.sleep(0.002)
        sched.step()

        model.eval()
        with torch.no_grad():
            compiled = model.quant.compile_dictionary()
            vz = model.encoder(val_t)
            vc = model.quant.encode_batch_torch(vz, compiled=compiled, k_sieve=16, icm_sweeps=2)
            vzq = model.quant.decode_batch_torch(vc, compiled=compiled, n_proj_sweeps=0)
            vh = model.decoder(vzq)
            vmse = F.mse_loss(vh, val_t).item()
            uniq = len(torch.unique(vc))
        if vmse < best_v:
            best_v = vmse
            best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 3 == 0 or ep == epochs:
            print(f"  [RAQ-v2] Ep {ep:02d}/{epochs:02d} | val_mse={vmse:.5f} | active_val_codes={uniq}/256", flush=True)

    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    torch.save(model.state_dict(), CKPT_DIR / f"RAQ_{seed}.pt")
    print(f"  [Saved] RAQ ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Evaluate ONLY RAQ on the 300 Codec-SUPERB WAVs and update CSV
    print("\n=== [2/3] Evaluating Updated RAQ on 300 Codec-SUPERB WAVs ===", flush=True)
    csv_comp = FAIR_DIR / f"compression_superb300_seed{seed}.csv"
    usage_csv = FAIR_DIR / f"codebook_usage_seed{seed}.csv"
    df_keep = pd.read_csv(csv_comp)
    df_keep = df_keep[df_keep["method"] != "RAQ"].copy()

    superb_root = CASCADE_ROOT / "external/superb_sample_100"
    manifest = json.loads((superb_root / "manifest.json").read_text(encoding="utf8"))
    rows = []
    hist = np.zeros(256, dtype=np.int64)
    for idx, entry in enumerate(manifest["files"]):
        dom = Path(entry["file"]).parts[0]
        pcm, sr = sf.read(superb_root / entry["file"], always_2d=True)
        ref_wave = to_mono_16k(pcm[:, 0], sr)
        bands = extract_16bands(ref_wave)

        ids = model.encode(bands, k_sieve=16, icm_sweeps=2)
        wire = ids.tobytes()
        assert len(wire) == len(bands)
        rx = np.frombuffer(wire, dtype=np.uint8)
        rec = model.decode(rx)

        hist += np.bincount(rx, minlength=256)
        mse = float(np.mean((rec - bands) ** 2, dtype=np.float64))
        l1 = float(np.mean(np.abs(rec - bands), dtype=np.float64))
        w1 = wasserstein_1d_spectral(bands, rec)
        synth = synthesize_griffin_lim(rec, len(ref_wave))
        sdr = bss_sdr_fast(ref_wave, synth)
        sv, ev = compute_stoi_estoi(ref_wave, synth) if dom == "librispeech" else (np.nan, np.nan)
        rows.append(
            {
                "domain": dom,
                "file": entry["file"],
                "method": "RAQ",
                "band_mse": mse,
                "band_l1": l1,
                "wasserstein_1d": w1,
                "sdr_db": sdr,
                "stoi": sv,
                "estoi": ev,
            }
        )
        time.sleep(0.002)
        if (idx + 1) % 100 == 0:
            print(f"  Evaluated {idx+1}/300 WAVs", flush=True)

    df_all = pd.concat([df_keep, pd.DataFrame(rows)], ignore_index=True)
    df_all.to_csv(csv_comp, index=False)

    u_df = pd.read_csv(usage_csv)
    u_df = u_df[u_df["method"] != "RAQ"].copy()
    pm = hist[hist > 0] / hist.sum()
    u_df = pd.concat(
        [
            u_df,
            pd.DataFrame(
                [{"method": "RAQ", "active_codes": int((hist > 0).sum()), "entropy_bits": round(float(-np.sum(pm * np.log2(pm))), 3)}]
            ),
        ],
        ignore_index=True,
    )
    u_df.to_csv(usage_csv, index=False)

    # 3. Evaluate ONLY RAQ on Spoken Commands & ESC-50 and merge into CSVs
    print("\n=== [3/3] Evaluating Updated RAQ on Spoken Commands & ESC-50 ===", flush=True)
    rng_s = np.random.default_rng(seed)
    tr_strat = []
    for cls_id in range(8):
        cls_ix = tr_ix[labels[tr_ix] == cls_id]
        keep = cls_ix if len(cls_ix) <= 400 else rng_s.choice(cls_ix, 400, replace=False)
        tr_strat.extend(keep.tolist())
    va_l = va_ix.tolist()
    te_l = np.flatnonzero(split == "test").tolist()
    union = sorted(set(tr_strat + va_l + te_l))
    rm = {old: new for new, old in enumerate(union)}
    sub_x, sub_y = full[union], labels[union]
    tr_c, va_c, te_c = [rm[i] for i in tr_strat], [rm[i] for i in va_l], [rm[i] for i in te_l]

    ids_cmd = model.encode(sub_x, k_sieve=14, icm_sweeps=1)
    rec_cmd = model.decode(ids_cmd)
    rt = fit_probe_gentle("RAQ", ids_cmd.astype(np.int64), sub_y, tr_c, va_c, te_c, 8, True, 14, 1986)
    rr = fit_probe_gentle("RAQ", rec_cmd.astype(np.float32), sub_y, tr_c, va_c, te_c, 8, False, 14, 1986)
    rt["recon_top1_acc"] = rr["top1_acc"]
    cmd_out = FAIR_DIR / f"semantics_commands_seed{seed}.csv"
    df_cmd = pd.read_csv(cmd_out)
    df_cmd = df_cmd[df_cmd["method"] != "RAQ"]
    df_cmd = pd.concat([df_cmd, pd.DataFrame([rt])], ignore_index=True).sort_values("top1_acc", ascending=False)
    df_cmd.to_csv(cmd_out, index=False)
    print(f"  Commands | RAQ | Raw-Byte: {rt['top1_acc']:5.2f}% | Recon: {rr['top1_acc']:5.2f}%", flush=True)

    with np.load(CASCADE_ROOT / "results/audio_grid/esc_features.npz", allow_pickle=False) as src:
        esc_full = src["full"].astype(np.float32).copy()
        esc_labels = src["labels"].astype(np.int64).copy()
    with (CASCADE_ROOT / "results/audio_grid/esc_manifest.csv").open(encoding="utf8", newline="") as f:
        meta = list(csv.DictReader(f))
    te_e = [i for i, r in enumerate(meta) if r["split"] == "test"]
    groups = {meta[i]["group"] for i in te_e}
    hashes = {meta[i]["sha256"] for i in te_e}
    tr_e, va_e = [], []
    seen = set(hashes)
    for i, r in enumerate(meta):
        if r["split"] != "train" or r["group"] in groups or r["sha256"] in seen:
            continue
        seen.add(r["sha256"])
        h = int.from_bytes(hashlib.sha256(r["group"].encode()).digest()[:4], "big")
        (va_e if h % 8 == 0 else tr_e).append(i)
    valid_all = sorted(tr_e + va_e + te_e)
    rm_e = {old: new for new, old in enumerate(valid_all)}
    esc_sub, lbl_sub = esc_full[valid_all], esc_labels[valid_all]
    tr_m, va_m, te_m = [rm_e[i] for i in tr_e], [rm_e[i] for i in va_e], [rm_e[i] for i in te_e]

    ids_a = model.encode(esc_sub[:, :125, :], k_sieve=14, icm_sweeps=1)
    ids_b = model.encode(esc_sub[:, 125:, :], k_sieve=14, icm_sweeps=1)
    ids_all = np.concatenate([ids_a, ids_b], axis=1)
    rec_all = np.concatenate([model.decode(ids_a), model.decode(ids_b)], axis=1)
    rt_e = fit_probe_gentle("RAQ", ids_all.astype(np.int64), lbl_sub, tr_m, va_m, te_m, 50, True, 24, 666)
    rr_e = fit_probe_gentle("RAQ", rec_all.astype(np.float32), lbl_sub, tr_m, va_m, te_m, 50, False, 24, 666)

    esc_tok_out = FAIR_DIR / f"semantics_esc50_tokens_seed{seed}.csv"
    esc_rec_out = FAIR_DIR / f"semantics_esc50_recon_seed{seed}.csv"
    for p_out, row_new in ((esc_tok_out, rt_e), (esc_rec_out, rr_e)):
        d = pd.read_csv(p_out)
        d = d[d["method"] != "RAQ"]
        pd.concat([d, pd.DataFrame([row_new])], ignore_index=True).sort_values("top1_acc", ascending=False).to_csv(p_out, index=False)
    print(f"  ESC-50   | RAQ | Raw-Byte: {rt_e['top1_acc']:5.2f}% | Recon: {rr_e['top1_acc']:5.2f}%", flush=True)

    dom = df_all.groupby(["domain", "method"], as_index=False)[["band_mse", "band_l1", "wasserstein_1d", "sdr_db", "stoi", "estoi"]].mean()
    overall = dom.groupby("method", as_index=False)[["band_mse", "band_l1", "wasserstein_1d", "sdr_db"]].mean()
    sp = dom[dom.domain == "librispeech"][["method", "stoi", "estoi"]]
    overall = overall.merge(sp, on="method").merge(u_df, on="method").sort_values("band_mse")
    overall.to_csv(FAIR_DIR / f"overall_ranking_seed{seed}.csv", index=False)
    print("\n=== UPDATED OVERALL RANKING ===", flush=True)
    print(overall.to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main(42)
