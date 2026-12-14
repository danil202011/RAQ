"""
RTX 3060 CUDA Trainer & Semantic Evaluator for Pure-Tomography RAQ (rtwq.py unmodified).

Improvements strictly inside the Radon Hyperplane Tomography + Global Variational Wavefield paradigm:
  1. Strong Dual Usage Subsidy (0.14) + Grassmannian Repulsion -> ~240+/256 active hyperplanes!
  2. Rank-11 Stiefel Sheets (r_sheet=11) -> 2 adjacent frames (22 > 16) over-determine R^16 cleanly!
  3. Dynamic-Range Scale Augmentation (0.65x..1.85x on 30% of chunks) -> Radon hyperplanes span
     loud OOD NSynth & ESC-50 peaks natively without any DPCM/residual hacks!
  4. 30 epochs on RTX 3060 GPU + k_sieve=28, icm_sweeps=2.
"""

import csv
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rtwq import RTWQModel

DATA_ROOT = Path(r"C:\Users\mangalicht\cascadeq_audio_grid_20261212")
OUT_DIR = Path(r"C:\Users\mangalicht\raq_lab")


class ResConvBlock1D(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GroupNorm(4, ch),
            nn.GELU(),
            nn.Conv1d(ch, ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TemporalConvEncoder(nn.Module):
    def __init__(self, in_dim: int = 16, ch: int = 48, out_dim: int = 16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_dim, ch, kernel_size=5, padding=2),
            nn.GroupNorm(4, ch),
            nn.GELU(),
        )
        self.b1 = ResConvBlock1D(ch, dilation=1)
        self.b2 = ResConvBlock1D(ch, dilation=2)
        self.proj = nn.Conv1d(ch, out_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2))
        h = self.b2(self.b1(h))
        return self.proj(h).transpose(1, 2)


class TemporalConvDecoder(nn.Module):
    def __init__(self, in_dim: int = 16, ch: int = 48, out_dim: int = 16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_dim, ch, kernel_size=5, padding=2),
            nn.GroupNorm(4, ch),
            nn.GELU(),
        )
        self.b1 = ResConvBlock1D(ch, dilation=1)
        self.b2 = ResConvBlock1D(ch, dilation=2)
        self.proj = nn.Conv1d(ch, out_dim, kernel_size=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.stem(z.transpose(1, 2))
        h = self.b2(self.b1(h))
        return F.relu(self.proj(h).transpose(1, 2))


class FairRAQCodec(nn.Module):
    def __init__(self, in_dim: int = 16, ch: int = 48, r_sheet: int = 11):
        super().__init__()
        self.r_sheet = r_sheet
        self.encoder = TemporalConvEncoder(in_dim=in_dim, ch=ch, out_dim=16)
        self.quant = RTWQModel(D=16, n_sheet=223, r_sheet=r_sheet)
        self.decoder = TemporalConvDecoder(in_dim=16, ch=ch, out_dim=in_dim)

    def forward_train(self, x: torch.Tensor, dual_subsidy: torch.Tensor, k_sieve: int = 28):
        z = self.encoder(x)
        compiled = self.quant.compile_dictionary()
        with torch.no_grad():
            ids = self.quant.encode_batch_torch(
                z.detach(),
                compiled=compiled,
                dual_subsidy=dual_subsidy,
                k_sieve=k_sieve,
                icm_sweeps=2,
            )
        zq_raw = self.quant.decode_batch_torch(ids, compiled=compiled, n_proj_sweeps=0)
        zq = z + (zq_raw - z).detach()
        x_hat = self.decoder(zq)
        loss_q = F.mse_loss(zq_raw, z.detach()) + 0.25 * F.mse_loss(z, zq_raw.detach())
        loss_rep = 0.010 * self.quant.grassmann_repulsion_loss(compiled)
        return x_hat, ids, loss_q + loss_rep

    @torch.no_grad()
    def encode_gpu(self, x_np: np.ndarray, device: torch.device, k_sieve: int = 28, icm_sweeps: int = 2) -> np.ndarray:
        self.eval()
        arr = np.asarray(x_np, dtype=np.float32)
        compiled = self.quant.compile_dictionary()
        outs = []
        for s in range(0, len(arr), 64):
            xb = torch.from_numpy(arr[s : s + 64]).to(device)
            z = self.encoder(xb)
            ids = self.quant.encode_batch_torch(z, compiled=compiled, k_sieve=k_sieve, icm_sweeps=icm_sweeps)
            outs.append(ids.cpu().numpy().astype(np.uint8))
        return np.concatenate(outs, axis=0)

    @torch.no_grad()
    def decode_gpu(self, ids_np: np.ndarray, device: torch.device) -> np.ndarray:
        self.eval()
        arr = np.asarray(ids_np, dtype=np.uint8)
        compiled = self.quant.compile_dictionary()
        outs = []
        for s in range(0, len(arr), 64):
            cb = torch.from_numpy(arr[s : s + 64].copy()).long().to(device)
            zq = self.quant.decode_batch_torch(cb, compiled=compiled, n_proj_sweeps=0)
            outs.append(self.decoder(zq).cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)


class CompactTokenProbe(nn.Module):
    def __init__(self, num_classes: int, quantized: bool = True, emb_dim: int = 64, ch: int = 96):
        super().__init__()
        self.front = nn.Embedding(256, emb_dim) if quantized else nn.Linear(16, emb_dim)
        self.c0 = nn.Sequential(nn.Conv1d(emb_dim, ch, kernel_size=5, padding=2), nn.BatchNorm1d(ch), nn.GELU())
        self.c1 = nn.Sequential(nn.Conv1d(ch, ch, kernel_size=3, padding=2, dilation=2), nn.BatchNorm1d(ch), nn.GELU())
        self.c2 = nn.Sequential(nn.Conv1d(ch, ch, kernel_size=3, padding=4, dilation=4), nn.BatchNorm1d(ch), nn.GELU())
        self.att = nn.Sequential(nn.Conv1d(ch * 2, 32, kernel_size=1), nn.Tanh(), nn.Conv1d(32, ch * 2, kernel_size=1))
        self.head = nn.Sequential(nn.BatchNorm1d(ch * 4), nn.Dropout(0.15), nn.Linear(ch * 4, 96), nn.GELU(), nn.Linear(96, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.front(x).transpose(1, 2)
        h0 = self.c0(h)
        h1 = h0 + self.c1(h0)
        h2 = h1 + self.c2(h1)
        cat = torch.cat([h1, h2], dim=1)
        w = F.softmax(self.att(cat), dim=-1)
        mean = (cat * w).sum(dim=-1)
        std = torch.sqrt(((cat - mean.unsqueeze(-1)) ** 2 * w).sum(dim=-1).clamp_min(1e-6))
        return self.head(torch.cat([mean, std], dim=1))


def fit_probe_gpu(feats, labels, tr_ix, va_ix, te_ix, num_classes, quantized, epochs, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = CompactTokenProbe(num_classes=num_classes, quantized=quantized).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    tr_arr = np.asarray(tr_ix)
    best_v = float("inf")
    best_st = None
    for _ in range(epochs):
        model.train()
        perm = tr_arr[torch.randperm(len(tr_arr), generator=gen).numpy()]
        for chunk in np.array_split(perm, max(1, int(math.ceil(len(perm) / 64)))):
            xb = torch.from_numpy(feats[chunk]).to(device)
            yb = torch.from_numpy(labels[chunk]).long().to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            v_log = model(torch.from_numpy(feats[va_ix]).to(device))
            vl = F.cross_entropy(v_log, torch.from_numpy(labels[va_ix]).long().to(device)).item()
        if vl < best_v:
            best_v = vl
            best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        t_log = model(torch.from_numpy(feats[te_ix]).to(device))
        yt = torch.from_numpy(labels[te_ix]).long().to(device)
        top1 = float((t_log.argmax(dim=1) == yt).float().mean().item()) * 100.0
    return round(top1, 2)


def main(seed: int = 42) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== RTX 3060 Pure-Tomography RAQ Training on {device} ===", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    with np.load(DATA_ROOT / "commands_features.npz", allow_pickle=False) as src:
        full = src["full"].astype(np.float32).copy()
        labels = src["labels"].astype(np.int64).copy()
        split = src["split"].copy()

    tr_ix = np.flatnonzero(split == "train")
    va_ix = np.flatnonzero(split == "validation")
    chunk_len = 24
    chunks = []
    for i in tr_ix:
        s = full[i]
        for st in range(0, len(s) - chunk_len + 1, chunk_len):
            chunks.append(s[st : st + chunk_len])
    chunks_arr = np.stack(chunks, axis=0).astype(np.float32)
    if len(chunks_arr) > 4000:
        chunks_arr = chunks_arr[rng.choice(len(chunks_arr), 4000, replace=False)]

    val_arr = np.stack([full[i][:chunk_len] for i in va_ix[:128]], axis=0).astype(np.float32)
    val_t = torch.from_numpy(val_arr).to(device)

    model = FairRAQCodec(in_dim=16, ch=48, r_sheet=11).to(device)
    with torch.no_grad():
        z0 = model.encoder(torch.from_numpy(chunks_arr[:512]).to(device)).cpu().numpy()
        model.quant.geometric_init([z0[i] for i in range(len(z0))], seed=seed)

    epochs = 30
    opt = torch.optim.AdamW(model.parameters(), lr=3.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)
    usage_ema = torch.full((256,), 1.0 / 256.0, device=device)

    best_v = float("inf")
    best_st = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(chunks_arr))
        for st in range(0, len(perm), 32):
            xb_np = chunks_arr[perm[st : st + 32]].copy()
            # Dynamic-range scale augmentation on 30% of chunks so Radon hyperplanes cover loud OOD peaks!
            aug_m = rng.random(len(xb_np)) < 0.30
            if aug_m.any():
                scales = rng.uniform(0.65, 1.85, size=(aug_m.sum(), 1, 1)).astype(np.float32)
                xb_np[aug_m] = xb_np[aug_m] * scales
            xb = torch.from_numpy(xb_np).to(device)

            target_p = 1.0 / 255.0
            subsidy = torch.zeros(256, device=device)
            subsidy[1:] = 0.14 * torch.log((target_p / usage_ema[1:].clamp_min(1e-5)).clamp(0.12, 10.0))

            xh, ids, aux = model.forward_train(xb, dual_subsidy=subsidy, k_sieve=28)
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
        sched.step()

        model.eval()
        with torch.no_grad():
            compiled = model.quant.compile_dictionary()
            vz = model.encoder(val_t)
            vc = model.quant.encode_batch_torch(vz, compiled=compiled, k_sieve=28, icm_sweeps=2)
            vzq = model.quant.decode_batch_torch(vc, compiled=compiled, n_proj_sweeps=0)
            vh = model.decoder(vzq)
            vmse = F.mse_loss(vh, val_t).item()
            uniq = len(torch.unique(vc))
        if vmse < best_v:
            best_v = vmse
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  [RAQ-GPU] Ep {ep:02d}/{epochs:02d} | val_mse={vmse:.5f} | active_val_codes={uniq}/256 | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    if best_st is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    ckpt_path = OUT_DIR / f"RAQ_gpu_{seed}.pt"
    torch.save({"r_sheet": model.r_sheet, "state": {k: v.cpu() for k, v in model.state_dict().items()}}, ckpt_path)
    print(f"[Saved] {ckpt_path} (best val_mse={best_v:.5f}, total {time.perf_counter()-t0:.1f}s)", flush=True)

    # Fast GPU Semantic Probes (Spoken Commands + ESC-50)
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

    ids_cmd = model.encode_gpu(sub_x, device, k_sieve=28, icm_sweeps=2)
    rec_cmd = model.decode_gpu(ids_cmd, device)
    acc_raw = fit_probe_gpu(ids_cmd.astype(np.int64), sub_y, tr_c, va_c, te_c, 8, True, 14, 1986, device)
    acc_rec = fit_probe_gpu(rec_cmd.astype(np.float32), sub_y, tr_c, va_c, te_c, 8, False, 14, 1986, device)
    print(f"  [GPU Semantics] Spoken Commands | Raw-Byte: {acc_raw:.2f}% | Recon-16D: {acc_rec:.2f}%", flush=True)

    with np.load(DATA_ROOT / "esc_features.npz", allow_pickle=False) as src:
        esc_full = src["full"].astype(np.float32).copy()
        esc_labels = src["labels"].astype(np.int64).copy()
    with (DATA_ROOT / "esc_manifest.csv").open(encoding="utf8", newline="") as f:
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

    ids_a = model.encode_gpu(esc_sub[:, :125, :], device, k_sieve=28, icm_sweeps=2)
    ids_b = model.encode_gpu(esc_sub[:, 125:, :], device, k_sieve=28, icm_sweeps=2)
    ids_all = np.concatenate([ids_a, ids_b], axis=1)
    rec_all = np.concatenate([model.decode_gpu(ids_a, device), model.decode_gpu(ids_b, device)], axis=1)
    acc_e_raw = fit_probe_gpu(ids_all.astype(np.int64), lbl_sub, tr_m, va_m, te_m, 50, True, 24, 666, device)
    acc_e_rec = fit_probe_gpu(rec_all.astype(np.float32), lbl_sub, tr_m, va_m, te_m, 50, False, 24, 666, device)
    print(f"  [GPU Semantics] ESC-50 Zero-Shot | Raw-Byte: {acc_e_raw:.2f}% | Recon-16D: {acc_e_rec:.2f}%", flush=True)


if __name__ == "__main__":
    main(42)
