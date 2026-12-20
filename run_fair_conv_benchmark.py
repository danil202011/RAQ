"""
Objective Fair Audio Quantization Benchmark (400.0 bit/s = 1 uint8 byte / 20 ms frame).

Every quantizer is evaluated at 100% of its native strength inside the EXACT SAME
Temporal Conv1D Neural Audio Codec backbone (ResConv1D Encoder + ResConv1D Decoder):
  - VQ-EMA:        256-code EMA VQ with dead-code revival + commitment loss
  - RVQ-EMA:       2-stage Residual VQ (16 x 16 = 256) with EMA + dead-code revival
  - FSQ:           Finite Scalar Quantization [8, 8, 4] = 256 (ICLR 2024)
  - LFQ:           Lookup-Free Quantization 2^8 binary hypercube + entropy loss (ICLR 2024)
  - BSQ:           Binary Spherical Quantization 2^8 on S^7 + entropy loss (ICLR 2025)
  - Predictive-VQ: Causal AR(2) temporal predictor + 256-code EMA residual VQ
  - RAQ (original): Unmodified RTWQModel from rtwq.py (Radon Hyperplane Tomography +
                    Global Variational Wavefield)

Hardware protection invariants enforced BEFORE importing numpy/scipy/torch:
  - Windows IDLE_PRIORITY_CLASS (0x00000040)
  - Hard-pinned to 1 single background logical core (8.3% max CPU, 0% UI/mouse lag)
  - KMP_BLOCKTIME=0, OMP_WAIT_POLICY=PASSIVE, 1 BLAS/Torch thread, micro-batches + yields.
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

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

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

from vector_quantize_pytorch import FSQ, ResidualVQ, VectorQuantize
from baselines import BSQQuantizer, LFQQuantizer
from rtwq import RTWQModel
from run_gentle_local_suite import (
    CASCADE_ROOT,
    CompactTokenProbe,
    bss_sdr_fast,
    compute_stoi_estoi,
    extract_16bands,
    fit_probe_gentle,
    load_commands_arrays,
    synthesize_griffin_lim,
    to_mono_16k,
    wasserstein_1d_spectral,
)

FAIR_DIR = Path(r"C:\Users\varfo\RTWQ\results_fair")
CKPT_DIR = FAIR_DIR / "checkpoints"
METHODS = ["VQ-EMA", "RVQ-EMA", "FSQ", "LFQ", "BSQ", "Predictive-VQ", "RAQ"]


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
        # x: (B, T, D)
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


class PredictiveLatentQuantizer(nn.Module):
    """Native AR(2) closed-loop predictive residual VQ-EMA inside latent space."""

    def __init__(self, dim: int = 16, n_codes: int = 256):
        super().__init__()
        self.a1 = nn.Parameter(torch.full((dim,), 0.72))
        self.a2 = nn.Parameter(torch.full((dim,), 0.08))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.vq = VectorQuantize(
            dim=dim,
            codebook_size=n_codes,
            decay=0.99,
            commitment_weight=1.0,
            kmeans_init=True,
            threshold_ema_dead_code=2,
        )

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = z.shape
        a1 = self.a1.clamp(-0.95, 1.15)
        a2 = self.a2.clamp(-0.60, 0.60)
        z_m1 = torch.zeros((B, D), device=z.device, dtype=z.dtype)
        z_m2 = torch.zeros((B, D), device=z.device, dtype=z.dtype)
        outs = []
        ids_list = []
        aux_total = torch.tensor(0.0, device=z.device, dtype=z.dtype)
        for t in range(T):
            pred = a1 * z_m1 + a2 * z_m2 + self.bias
            res = z[:, t] - pred
            q_res, ids, aux = self.vq(res)
            z_hat = pred + q_res
            outs.append(z_hat)
            ids_list.append(ids)
            aux_total = aux_total + aux
            z_m2 = z_m1
            z_m1 = z_hat.detach()
        return torch.stack(outs, dim=1), torch.stack(ids_list, dim=1), aux_total / max(T, 1)

    @torch.no_grad()
    def decode_ids(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        D = self.a1.shape[0]
        a1 = self.a1.clamp(-0.95, 1.15)
        a2 = self.a2.clamp(-0.60, 0.60)
        z_m1 = torch.zeros((B, D), device=ids.device, dtype=a1.dtype)
        z_m2 = torch.zeros((B, D), device=ids.device, dtype=a1.dtype)
        outs = []
        for t in range(T):
            pred = a1 * z_m1 + a2 * z_m2 + self.bias
            q_res = self.vq.get_output_from_indices(ids[:, t].long())
            z_hat = pred + q_res
            outs.append(z_hat)
            z_m2 = z_m1
            z_m1 = z_hat
        return torch.stack(outs, dim=1)


class FairConvCodec(nn.Module):
    """Unified Temporal Conv1D Codec where ONLY the 1-byte/frame quantizer changes."""

    def __init__(self, kind: str, in_dim: int = 16, ch: int = 48):
        super().__init__()
        self.kind = kind
        if kind == "FSQ":
            lat_dim = 3
            self.quant = FSQ(levels=[8, 8, 4])
        elif kind == "LFQ":
            lat_dim = 8
            self.quant = LFQQuantizer()
        elif kind == "BSQ":
            lat_dim = 8
            self.quant = BSQQuantizer()
        elif kind == "VQ-EMA":
            lat_dim = 16
            self.quant = VectorQuantize(
                dim=16,
                codebook_size=256,
                decay=0.99,
                commitment_weight=1.0,
                kmeans_init=True,
                threshold_ema_dead_code=2,
            )
        elif kind == "RVQ-EMA":
            lat_dim = 16
            self.quant = ResidualVQ(
                dim=16,
                num_quantizers=2,
                codebook_size=16,
                decay=0.99,
                commitment_weight=1.0,
                kmeans_init=True,
                threshold_ema_dead_code=2,
            )
        elif kind == "Predictive-VQ":
            lat_dim = 16
            self.quant = PredictiveLatentQuantizer(16, 256)
        elif kind == "RAQ":
            lat_dim = 16
            self.quant = RTWQModel(D=16, n_sheet=223, r_sheet=8)
        else:
            raise ValueError(f"Unknown kind: {kind}")

        self.lat_dim = lat_dim
        self.encoder = TemporalConvEncoder(in_dim=in_dim, ch=ch, out_dim=lat_dim)
        self.decoder = TemporalConvDecoder(in_dim=lat_dim, ch=ch, out_dim=in_dim)

    def _quantize_seq(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = z.shape
        if self.kind == "Predictive-VQ":
            return self.quant(z)
        elif self.kind == "RAQ":
            z_pos = F.softplus(z)
            compiled = self.quant.compile_dictionary()
            with torch.no_grad():
                ids = self.quant.encode_batch_torch(z_pos.detach(), compiled=compiled, k_sieve=10, icm_sweeps=1)
            zq_raw = self.quant.decode_batch_torch(ids, compiled=compiled, n_proj_sweeps=2)
            zq = z_pos + (zq_raw - z_pos).detach()
            aux = F.mse_loss(zq_raw, z_pos.detach()) + 0.25 * F.mse_loss(z_pos, zq_raw.detach())
            return zq, ids, aux
        elif self.kind == "FSQ":
            zq, ids = self.quant(z)
            return zq, ids.long(), z.new_zeros(())
        elif self.kind in ("LFQ", "BSQ"):
            zq_f, ids_f, aux = self.quant(z.reshape(B * T, D))
            return zq_f.reshape(B, T, D), ids_f.reshape(B, T).long(), aux
        elif self.kind == "VQ-EMA":
            zq, ids, aux = self.quant(z)
            return zq, ids.long(), aux.mean()
        elif self.kind == "RVQ-EMA":
            zq, indices, commit = self.quant(z)
            ids = indices[:, :, 0] * 16 + indices[:, :, 1]
            return zq, ids.long(), commit.mean()
        else:
            raise ValueError(self.kind)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        zq, ids, aux = self._quantize_seq(z)
        x_hat = self.decoder(zq)
        return x_hat, ids, aux

    @torch.no_grad()
    def encode(self, x_np: np.ndarray) -> np.ndarray:
        self.eval()
        arr = np.asarray(x_np, dtype=np.float32)
        single = arr.ndim == 2
        if single:
            arr = arr[None, ...]
        out = []
        compiled = self.quant.compile_dictionary() if self.kind == "RAQ" else None
        bs = 12 if self.kind == "RAQ" else 32
        for s in range(0, len(arr), bs):
            xb = torch.from_numpy(arr[s : s + bs])
            z = self.encoder(xb)
            if self.kind == "RAQ":
                z_pos = F.softplus(z)
                ids = self.quant.encode_batch_torch(z_pos, compiled=compiled, k_sieve=10, icm_sweeps=1)
                time.sleep(0.002)
            else:
                _, ids, _ = self._quantize_seq(z)
            out.append(ids.cpu().numpy().astype(np.uint8))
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
        compiled = self.quant.compile_dictionary() if self.kind == "RAQ" else None
        bs = 16 if self.kind == "RAQ" else 32
        for s in range(0, len(arr), bs):
            cb = torch.from_numpy(arr[s : s + bs].copy()).long()
            if self.kind == "Predictive-VQ":
                zq = self.quant.decode_ids(cb)
            elif self.kind == "RAQ":
                zq = self.quant.decode_batch_torch(cb, compiled=compiled, n_proj_sweeps=2)
            elif self.kind == "VQ-EMA":
                zq = self.quant.get_output_from_indices(cb)
            elif self.kind == "RVQ-EMA":
                idx_pair = torch.stack([cb // 16, cb % 16], dim=-1)
                zq = self.quant.get_output_from_indices(idx_pair)
            elif self.kind == "FSQ":
                zq = self.quant.indices_to_codes(cb)
            elif self.kind in ("LFQ", "BSQ"):
                zq = self.quant.indices_to_codes(cb)
            else:
                raise ValueError(self.kind)
            xh = self.decoder(zq)
            out.append(xh.cpu().numpy().astype(np.float32))
        res = np.concatenate(out, axis=0)
        return res[0] if single else res


def train_fair_codec(
    kind: str,
    train_seqs: List[np.ndarray],
    val_seqs: List[np.ndarray],
    seed: int = 42,
    epochs: int = 18,
    chunk_len: int = 24,
    batch_size: int = 24,
) -> FairConvCodec:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = FairConvCodec(kind=kind, in_dim=16, ch=48)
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

    # For RAQ, initialize its hyperplane dictionary from initial encoder latent distribution
    if kind == "RAQ":
        with torch.no_grad():
            z0 = F.softplus(model.encoder(torch.from_numpy(chunks_arr[:256]))).numpy()
            model.quant.geometric_init([z0[i] for i in range(len(z0))], seed=seed)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    best_v = float("inf")
    best_st = None
    bs = 16 if kind == "RAQ" else batch_size
    n_ep = 12 if kind == "RAQ" else epochs

    for ep in range(1, n_ep + 1):
        model.train()
        perm = rng.permutation(len(chunks_arr))
        for st in range(0, len(perm), bs):
            xb = torch.from_numpy(chunks_arr[perm[st : st + bs]])
            xh, _, aux = model(xb)
            loss_rec = F.mse_loss(xh, xb) + 0.25 * F.l1_loss(xh, xb)
            loss_vel = 0.25 * F.mse_loss(xh[:, 1:] - xh[:, :-1], xb[:, 1:] - xb[:, :-1])
            loss = loss_rec + loss_vel + aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            time.sleep(0.002)
        sched.step()

        model.eval()
        with torch.no_grad():
            vh, vc, _ = model(val_t)
            vmse = F.mse_loss(vh, val_t).item()
            uniq = len(torch.unique(vc))
        if vmse < best_v:
            best_v = vmse
            best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep == n_ep or ep % 6 == 0:
            print(f"  [{kind:13s}] Ep {ep:02d}/{n_ep:02d} | val_mse={vmse:.5f} | active_codes={uniq}/256", flush=True)

    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    return model


def run_sanity() -> None:
    rng = np.random.default_rng(1)
    toy = [np.abs(rng.standard_normal((24, 16)).astype(np.float32)) for _ in range(32)]
    for k in ("VQ-EMA", "FSQ", "BSQ", "Predictive-VQ", "RAQ"):
        t0 = time.perf_counter()
        m = train_fair_codec(k, toy, toy[:8], seed=1, epochs=2, chunk_len=16, batch_size=8)
        ids = m.encode(toy[0])
        rec = m.decode(ids)
        assert ids.dtype == np.uint8 and rec.shape == toy[0].shape and np.isfinite(rec).all()
        print(f"Sanity OK {k:13s}: {time.perf_counter()-t0:.2f}s | ids={ids.shape}", flush=True)


def run_all(seed: int = 42) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    full, labels, split = load_commands_arrays()
    tr_ix = np.flatnonzero(split == "train")
    va_ix = np.flatnonzero(split == "validation")
    train_seqs = [full[i] for i in tr_ix]
    val_seqs = [full[i] for i in va_ix]

    # 1. Train all 7 fair Conv1D codecs
    print("=== [1/3] Training 7 Fair Conv1D Audio Codecs (400.0 bit/s = 1 byte/20ms) ===", flush=True)
    models: Dict[str, FairConvCodec] = {}
    for m_name in METHODS:
        pt = CKPT_DIR / f"{m_name}_{seed}.pt"
        if pt.exists():
            m = FairConvCodec(kind=m_name, in_dim=16, ch=48)
            m.load_state_dict(torch.load(pt, map_location="cpu", weights_only=False))
            m.eval()
            models[m_name] = m
            print(f"  [Loaded] {m_name}", flush=True)
        else:
            t0 = time.perf_counter()
            m = train_fair_codec(m_name, train_seqs, val_seqs, seed=seed)
            torch.save(m.state_dict(), pt)
            models[m_name] = m
            print(f"  [Saved]  {m_name} ({time.perf_counter()-t0:.1f}s)", flush=True)
        gc.collect()

    # 2. Evaluate 300-WAV Codec-SUPERB Compression + STOI/ESTOI
    csv_comp = FAIR_DIR / f"compression_superb300_seed{seed}.csv"
    usage_csv = FAIR_DIR / f"codebook_usage_seed{seed}.csv"
    if not csv_comp.exists():
        print("\n=== [2/3] Evaluating 300 Codec-SUPERB WAVs (LibriSpeech + NSynth + ESC-50) ===", flush=True)
        superb_root = CASCADE_ROOT / "external/superb_sample_100"
        manifest = json.loads((superb_root / "manifest.json").read_text(encoding="utf8"))
        rows = []
        hists = {m: np.zeros(256, dtype=np.int64) for m in METHODS}

        for idx, entry in enumerate(manifest["files"]):
            dom = Path(entry["file"]).parts[0]
            pcm, sr = sf.read(superb_root / entry["file"], always_2d=True)
            ref_wave = to_mono_16k(pcm[:, 0], sr)
            bands = extract_16bands(ref_wave)

            for m_name in METHODS:
                m = models[m_name]
                ids = m.encode(bands)
                wire = ids.tobytes()
                assert len(wire) == len(bands)
                rx = np.frombuffer(wire, dtype=np.uint8)
                rec = m.decode(rx)

                hists[m_name] += np.bincount(rx, minlength=256)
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
                        "method": m_name,
                        "band_mse": mse,
                        "band_l1": l1,
                        "wasserstein_1d": w1,
                        "sdr_db": sdr,
                        "stoi": sv,
                        "estoi": ev,
                    }
                )
            time.sleep(0.003)
            if (idx + 1) % 60 == 0:
                print(f"  Evaluated {idx+1}/300 WAVs", flush=True)

        pd.DataFrame(rows).to_csv(csv_comp, index=False)
        u_rows = []
        for m_name in METHODS:
            h = hists[m_name]
            pm = h[h > 0] / h.sum()
            u_rows.append(
                {
                    "method": m_name,
                    "active_codes": int((h > 0).sum()),
                    "entropy_bits": round(float(-np.sum(pm * np.log2(pm))), 3),
                }
            )
        pd.DataFrame(u_rows).to_csv(usage_csv, index=False)

    # 3. Semantics: Spoken Commands (8-class) + ESC-50 Zero-Shot (50-class)
    print("\n=== [3/3] Semantic Probes (Spoken Commands 8-class + ESC-50 50-class) ===", flush=True)
    cmd_out = FAIR_DIR / f"semantics_commands_seed{seed}.csv"
    if not cmd_out.exists():
        rng = np.random.default_rng(seed)
        tr_strat = []
        for cls_id in range(8):
            cls_ix = tr_ix[labels[tr_ix] == cls_id]
            keep = cls_ix if len(cls_ix) <= 400 else rng.choice(cls_ix, 400, replace=False)
            tr_strat.extend(keep.tolist())
        va_l = va_ix.tolist()
        te_l = np.flatnonzero(split == "test").tolist()
        union = sorted(set(tr_strat + va_l + te_l))
        rm = {old: new for new, old in enumerate(union)}
        sub_x = full[union]
        sub_y = labels[union]
        tr_c, va_c, te_c = [rm[i] for i in tr_strat], [rm[i] for i in va_l], [rm[i] for i in te_l]

        cmd_rows = []
        sky = fit_probe_gentle("Unquantized-Skyline", sub_x, sub_y, tr_c, va_c, te_c, 8, False, 14, 1986)
        sky["recon_top1_acc"] = sky["top1_acc"]
        cmd_rows.append(sky)
        for m_name in METHODS:
            ids = models[m_name].encode(sub_x)
            rec = models[m_name].decode(ids)
            rt = fit_probe_gentle(m_name, ids.astype(np.int64), sub_y, tr_c, va_c, te_c, 8, True, 14, 1986)
            rr = fit_probe_gentle(m_name, rec.astype(np.float32), sub_y, tr_c, va_c, te_c, 8, False, 14, 1986)
            rt["recon_top1_acc"] = rr["top1_acc"]
            cmd_rows.append(rt)
            print(f"  Commands | {m_name:13s} | Raw-Byte: {rt['top1_acc']:5.2f}% | Recon: {rr['top1_acc']:5.2f}%", flush=True)
        pd.DataFrame(cmd_rows).sort_values("top1_acc", ascending=False).to_csv(cmd_out, index=False)

    esc_tok_out = FAIR_DIR / f"semantics_esc50_tokens_seed{seed}.csv"
    esc_rec_out = FAIR_DIR / f"semantics_esc50_recon_seed{seed}.csv"
    if not (esc_tok_out.exists() and esc_rec_out.exists()):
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
        rm = {old: new for new, old in enumerate(valid_all)}
        esc_sub = esc_full[valid_all]
        lbl_sub = esc_labels[valid_all]
        tr_m, va_m, te_m = [rm[i] for i in tr_e], [rm[i] for i in va_e], [rm[i] for i in te_e]

        tok_rows = []
        rec_rows = [fit_probe_gentle("Unquantized-Skyline", esc_sub, lbl_sub, tr_m, va_m, te_m, 50, False, 24, 666)]
        for m_name in METHODS:
            ids_a = models[m_name].encode(esc_sub[:, :125, :])
            ids_b = models[m_name].encode(esc_sub[:, 125:, :])
            ids_all = np.concatenate([ids_a, ids_b], axis=1)
            rec_all = np.concatenate([models[m_name].decode(ids_a), models[m_name].decode(ids_b)], axis=1)
            rt = fit_probe_gentle(m_name, ids_all.astype(np.int64), lbl_sub, tr_m, va_m, te_m, 50, True, 24, 666)
            rr = fit_probe_gentle(m_name, rec_all.astype(np.float32), lbl_sub, tr_m, va_m, te_m, 50, False, 24, 666)
            tok_rows.append(rt)
            rec_rows.append(rr)
            print(
                f"  ESC-50   | {m_name:13s} | Raw-Byte: {rt['top1_acc']:5.2f}% | Recon: {rr['top1_acc']:5.2f}%",
                flush=True,
            )
        pd.DataFrame(tok_rows).sort_values("top1_acc", ascending=False).to_csv(esc_tok_out, index=False)
        pd.DataFrame(rec_rows).sort_values("top1_acc", ascending=False).to_csv(esc_rec_out, index=False)

    # Print final summary
    df = pd.read_csv(csv_comp)
    usage = pd.read_csv(usage_csv)
    dom = df.groupby(["domain", "method"], as_index=False)[["band_mse", "band_l1", "wasserstein_1d", "sdr_db", "stoi", "estoi"]].mean()
    overall = dom.groupby("method", as_index=False)[["band_mse", "band_l1", "wasserstein_1d", "sdr_db"]].mean()
    sp = dom[dom.domain == "librispeech"][["method", "stoi", "estoi"]]
    overall = overall.merge(sp, on="method").merge(usage, on="method").sort_values("band_mse")
    overall.to_csv(FAIR_DIR / f"overall_ranking_seed{seed}.csv", index=False)
    print("\n=== FAIR CONV1D BENCHMARK: OVERALL COMPRESSION & WAVEFORM RANKING ===", flush=True)
    print(overall.to_string(index=False), flush=True)
    print("\n=== FAIR CONV1D BENCHMARK: SPOKEN COMMANDS SEMANTICS ===", flush=True)
    print(pd.read_csv(cmd_out).to_string(index=False), flush=True)
    print("\n=== FAIR CONV1D BENCHMARK: ESC-50 ZERO-SHOT RAW-BYTE SEMANTICS ===", flush=True)
    print(pd.read_csv(esc_tok_out).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["sanity", "all"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "sanity":
            run_sanity()
        else:
            run_all(args.seed)
