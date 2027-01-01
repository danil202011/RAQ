"""Reproducible A/B Benchmark & Unit Verification for Danil's Idea #2:
Adaptive R-Bounded Hyperplanes:
    H_i = { x : u_i^T x = y_i,  ||x - c_i|| <= R_i }

Tests:
  0. Exact Pythagoras disk geometry (`project_bounded_hyperplane_disk`) for both |d| <= R and outlier |d| > R.
  1. Oblique / correlated multi-hyperplane RAQ (`solve_bounded_hyperplanes` vs OLD-LS & OLD-POCS).
  2. Dense random planes near Marchenko-Pastur cliff (D=64, K=32/48/56, 2-bit).
  3. Robustness under 5% bit-flip corruption (oblique RAQ).
  4. Bitrate / compression equivalence (1b/2b/3b/4b per slice).
  5. `ProgressiveRadonWeb.decode(..., adaptive_r_bounds=True)` on clean & corrupted streams.
  6. Compression gain of 0-bit causal adaptive `R_t` scale vs fixed global & 16-bit/frame explicit scale.
  7. Pure white Gaussian noise minimax non-degradation check!
"""
from __future__ import annotations

import math
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from raq2 import (
    ProgressiveRadonWeb,
    build_rotated_stiefel_frames,
    get_lloyd_max,
    project_bounded_hyperplane_disk,
    solve_bounded_hyperplanes,
)


def snr_db(x: torch.Tensor, x_hat: torch.Tensor) -> float:
    sig = x.pow(2).mean().item()
    err = (x - x_hat).pow(2).mean().clamp(min=1e-12).item()
    return 10.0 * math.log10(sig / err)


def make_smooth_jumps(T: int = 256, D: int = 64, seed: int = 101) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(T, D)
    cur = torch.randn(D, generator=g) * 0.8
    for t in range(T):
        if t in (64, 128, 192):
            cur = torch.randn(D, generator=g) * 1.5
        else:
            cur = 0.94 * cur + 0.18 * torch.randn(D, generator=g)
        x[t] = cur
    return x


def make_varying_energy_audio(T: int = 256, D: int = 64, seed: int = 202) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(T, D)
    cur = torch.randn(D, generator=g) * 0.15
    for t in range(T):
        if t < 64:
            amp = 0.08
        elif t < 128:
            amp = 0.55
        elif t < 170:
            amp = 0.04
        elif t == 170:
            cur = torch.randn(D, generator=g) * 1.6
            amp = 0.40
        else:
            amp = 0.25
        cur = 0.93 * cur + amp * torch.randn(D, generator=g)
        x[t] = cur
    return x


def test_0_exact_pythagoras_disk_projection():
    """Verifies exact constraints u^T x = y AND ||x - c|| <= R (plus safe outlier clamping when |d| > R)."""
    torch.manual_seed(0)
    D = 64
    u = torch.randn(D)
    u = u / u.norm()
    c = torch.randn(D)
    z = c + 10.0 * torch.randn(D)  # far point!

    # Case 1: Consistent plane (|d| = 0.5 < R = 2.0) -> must lie EXACTLY on plane AND inside/on ball!
    y_ok = float((u @ c).item()) + 0.5
    x_proj = project_bounded_hyperplane_disk(z, u, y_ok, c, r_ball=2.0)
    assert abs(float((u @ x_proj).item()) - y_ok) < 1e-5, "Point left hyperplane!"
    assert float((x_proj - c).norm().item()) <= 2.0 + 1e-5, "Point escaped R-ball!"

    # Case 2: Outlier / corrupted plane (|d| = 9.0 > R = 2.0) -> must clamp safely to ball boundary ||x - c|| == R!
    y_bad = float((u @ c).item()) + 9.0
    x_clamp = project_bounded_hyperplane_disk(z, u, y_bad, c, r_ball=2.0)
    assert abs(float((x_clamp - c).norm().item()) - 2.0) < 1e-5, "Outlier plane escaped R-ball!"
    print("[PASS] Test 0: Exact Pythagoras disk projection H_i = {u^T x = y, ||x - c|| <= R} verified!")


@torch.no_grad()
def run_oblique_solver(
    x: torch.Tensor,
    K: int = 32,
    bits_per_slice: int = 3,
    angle_corr: float = 0.85,
    mode: str = "old_ls",
    pocs_iters: int = 6,
    corrupt_rate: float = 0.0,
    rho: float = 0.94,
    seed: int = 42,
):
    T, D = x.shape
    g = torch.Generator().manual_seed(seed)

    base_dir = torch.randn(T, 1, D, generator=g)
    base_dir = base_dir / base_dir.norm(dim=-1, keepdim=True)
    rand_dirs = torch.randn(T, K, D, generator=g)
    rand_dirs = rand_dirs / rand_dirs.norm(dim=-1, keepdim=True)
    U = angle_corr * base_dir + math.sqrt(max(1.0 - angle_corr**2, 1e-4)) * rand_dirs
    U = U / U.norm(dim=-1, keepdim=True)

    centroids, thresholds, mse_unit = get_lloyd_max(bits_per_slice, dist="gaussian")
    proj_true = torch.einsum("tkd,td->tk", U, x)
    sc = proj_true.std().clamp(min=1e-5)
    idx = torch.bucketize(proj_true / sc, thresholds)

    if corrupt_rate > 0.0:
        gc = torch.Generator().manual_seed(seed + 777)
        mask = torch.rand(idx.shape, generator=gc) < corrupt_rate
        n_bins = (1 << bits_per_slice) - 1
        idx = idx.clone()
        idx[mask] = n_bins - idx[mask]

    y_q = centroids[idx] * sc
    sigma_q2 = float(mse_unit) * float(sc.item() ** 2)

    t0 = time.perf_counter()
    x_hat = torch.zeros_like(x)
    eye_k = torch.eye(K)

    for t in range(T):
        c = torch.zeros(D) if t == 0 else rho * x_hat[t - 1]
        ut = U[t]
        yt = y_q[t]
        if mode == "old_ls":
            G = ut @ ut.T + 1e-6 * eye_k
            z = c + ut.T @ torch.linalg.solve(G, yt - (ut @ c))
        elif mode == "old_pocs":
            z = c.clone()
            for _ in range(pocs_iters):
                for i in range(K):
                    ui = ut[i]
                    z = z + (yt[i] - torch.dot(ui, z)) * ui
        elif mode == "new_danil":
            z, _ = solve_bounded_hyperplanes(ut, yt, c, sigma_q_sq=sigma_q2, robust_sigma=3.0)
        else:
            raise ValueError(mode)
        x_hat[t] = z

    dt_ms = (time.perf_counter() - t0) * 1000.0
    bpc = (K * bits_per_slice) / float(D)
    return x_hat, bpc, dt_ms


@torch.no_grad()
def main():
    print("=" * 104)
    print("A/B BENCHMARK & VERIFICATION: OLD (Unbounded Hyperplanes) vs NEW (Danil's Adaptive R_i-Bounds H_i)")
    print("=" * 104)
    test_0_exact_pythagoras_disk_projection()

    x_sig = make_smooth_jumps(T=256, D=64, seed=101)

    print("\n[1] Oblique / Correlated Hyperplanes (D=64, T=256, K=32, 3-bit, bpc=1.50, 0 extra bits):")
    for corr in (0.0, 0.70, 0.88, 0.95):
        h_ols, _, ms_ols = run_oblique_solver(x_sig, K=32, bits_per_slice=3, angle_corr=corr, mode="old_ls")
        h_opc, _, ms_opc = run_oblique_solver(x_sig, K=32, bits_per_slice=3, angle_corr=corr, mode="old_pocs")
        h_new, _, ms_new = run_oblique_solver(x_sig, K=32, bits_per_slice=3, angle_corr=corr, mode="new_danil")
        s_ols, s_opc, s_new = snr_db(x_sig, h_ols), snr_db(x_sig, h_opc), snr_db(x_sig, h_new)
        assert s_new > s_ols and s_new > s_opc, f"Expected NEW ({s_new}) > OLD-LS ({s_ols}) & OLD-POCS ({s_opc})"
        print(f"  corr={corr:.2f} | OLD-LS={s_ols:6.2f}dB ({ms_ols:4.0f}ms) | OLD-POCS={s_opc:6.2f}dB ({ms_opc:4.0f}ms) | "
              f"NEW-Danil={s_new:6.2f}dB ({ms_new:4.0f}ms) | vs LS={s_new-s_ols:+.2f}dB, vs POCS={s_new-s_opc:+.2f}dB ({ms_opc/ms_new:.1f}x faster)")

    print("\n[2] Dense Random Planes — Marchenko-Pastur Cliff (D=64, angle_corr=0.0, 2-bit):")
    for K in (32, 48, 56):
        h_ols, bpc, ms_ols = run_oblique_solver(x_sig, K=K, bits_per_slice=2, angle_corr=0.0, mode="old_ls")
        h_opc, _,   ms_opc = run_oblique_solver(x_sig, K=K, bits_per_slice=2, angle_corr=0.0, mode="old_pocs")
        h_new, _,   ms_new = run_oblique_solver(x_sig, K=K, bits_per_slice=2, angle_corr=0.0, mode="new_danil")
        s_ols, s_opc, s_new = snr_db(x_sig, h_ols), snr_db(x_sig, h_opc), snr_db(x_sig, h_new)
        assert s_new > s_ols and s_new > s_opc
        print(f"  K={K:2d} (bpc={bpc:.2f}) | OLD-LS={s_ols:6.2f}dB ({ms_ols:4.0f}ms) | OLD-POCS={s_opc:6.2f}dB ({ms_opc:4.0f}ms) | "
              f"NEW-Danil={s_new:6.2f}dB ({ms_new:4.0f}ms) | vs LS={s_new-s_ols:+.2f}dB, vs POCS={s_new-s_opc:+.2f}dB ({ms_opc/ms_new:.1f}x faster)")

    print("\n[3] 5% Bit-Flip Corruption (D=64, K=32, 3-bit, corr=0.85):")
    h_ols, _, ms_ols = run_oblique_solver(x_sig, K=32, bits_per_slice=3, angle_corr=0.85, mode="old_ls", corrupt_rate=0.05)
    h_opc, _, ms_opc = run_oblique_solver(x_sig, K=32, bits_per_slice=3, angle_corr=0.85, mode="old_pocs", corrupt_rate=0.05)
    h_new, _, ms_new = run_oblique_solver(x_sig, K=32, bits_per_slice=3, angle_corr=0.85, mode="new_danil", corrupt_rate=0.05)
    s_ols, s_opc, s_new = snr_db(x_sig, h_ols), snr_db(x_sig, h_opc), snr_db(x_sig, h_new)
    print(f"  OLD-LS={s_ols:6.2f}dB ({ms_ols:.1f}ms) | OLD-POCS={s_opc:6.2f}dB ({ms_opc:.1f}ms) | "
          f"NEW-Danil={s_new:6.2f}dB ({ms_new:.1f}ms) | {s_new-s_ols:+.2f}dB vs LS, {s_new-s_opc:+.2f}dB vs POCS")
    assert s_new > s_ols + 2.0 and s_new > s_opc + 0.3

    print("\n[4] Bitrate / Compression Equivalence (D=64, K=32, corr=0.88):")
    snr_by_bps = {}
    for bps in (1, 2, 3, 4):
        h_ols, bpc, _ = run_oblique_solver(x_sig, K=32, bits_per_slice=bps, angle_corr=0.88, mode="old_ls")
        h_opc, _,   _ = run_oblique_solver(x_sig, K=32, bits_per_slice=bps, angle_corr=0.88, mode="old_pocs")
        h_new, _,   _ = run_oblique_solver(x_sig, K=32, bits_per_slice=bps, angle_corr=0.88, mode="new_danil")
        snr_by_bps[bps] = (snr_db(x_sig, h_ols), snr_db(x_sig, h_opc), snr_db(x_sig, h_new))
        print(f"  {bps}b/slice (bpc={bpc:.2f}) | OLD-LS={snr_by_bps[bps][0]:6.2f} dB | OLD-POCS={snr_by_bps[bps][1]:6.2f} dB | NEW-Danil={snr_by_bps[bps][2]:6.2f} dB")
    # 1-bit NEW beats 2-bit OLD-LS (2x smaller file at higher quality!)
    assert snr_by_bps[1][2] > snr_by_bps[2][0]

    print("\n[5] ProgressiveRadonWeb.decode(..., adaptive_r_bounds=True) — Clean vs Corrupted:")
    x_aud = make_varying_energy_audio(T=256, D=64, seed=202).unsqueeze(0)
    web = ProgressiveRadonWeb(max_slices=8, bits_per_slice=3, s_min=0.04, seed=2026)
    pkt = web.encode(x_aud, adaptive_waterfill=True)

    t0 = time.perf_counter()
    o_co, _ = web.decode(pkt, adaptive_r_bounds=False)
    ms_co = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    o_cn, _ = web.decode(pkt, adaptive_r_bounds=True)
    ms_cn = (time.perf_counter() - t0) * 1000.0

    g_c = torch.Generator().manual_seed(777)
    corrupt_idx = pkt.indices.clone()
    corrupt_idx[torch.rand(corrupt_idx.shape, generator=g_c) < 0.04] = 7 - corrupt_idx[torch.rand(corrupt_idx.shape, generator=torch.Generator().manual_seed(777)) < 0.04]
    pkt_bad = type(pkt)(**{**pkt.__dict__, "indices": corrupt_idx, "scales": pkt.scales.clone()})
    pkt_bad.scales[0, [40, 100, 160, 210]] *= 9.0

    o_bo, _ = web.decode(pkt_bad, adaptive_r_bounds=False)
    o_bn, _ = web.decode(pkt_bad, adaptive_r_bounds=True)
    s_co, s_cn = snr_db(x_aud, o_co), snr_db(x_aud, o_cn)
    s_bo, s_bn = snr_db(x_aud, o_bo), snr_db(x_aud, o_bn)
    assert abs(s_cn - s_co) < 0.05, f"Clean regression: {s_co} -> {s_cn}"
    assert s_bn > s_bo + 0.8, f"Expected corruption recovery > +0.8 dB, got {s_bn - s_bo:+.2f} dB"
    print(f"  CLEAN     | OLD={s_co:6.2f} dB ({ms_co:.1f}ms) -> NEW={s_cn:6.2f} dB ({ms_cn:.1f}ms, {ms_cn/ms_co:.2f}x) | diff={s_cn-s_co:+.2f} dB")
    print(f"  CORRUPTED | OLD={s_bo:6.2f} dB (MaxErr={(x_aud-o_bo).abs().max().item():.2f}) -> NEW={s_bn:6.2f} dB (MaxErr={(x_aud-o_bn).abs().max().item():.2f}) | GAIN={s_bn-s_bo:+.2f} dB")

    print("\n[6] Compression — 0-Bit Causal Adaptive R_t Scale vs Fixed / fp16 Explicit Scale:")
    T, D, M, bps = 256, 64, 8, 3
    U = build_rotated_stiefel_frames(T, D, M, seed=2026)
    centroids, thresholds, _ = get_lloyd_max(bps, dist="gaussian")
    x0 = x_aud[0]
    rho = 0.93
    global_sc = float((x0[1:] - rho * x0[:-1]).pow(2).mean().sqrt().item())

    def run_scale_codec(scale_mode: str):
        t0 = time.perf_counter()
        x_hat = torch.zeros_like(x0)
        sc_adapt = float(x0[0].pow(2).mean().sqrt().item())
        for t in range(T):
            pred = torch.zeros(D) if t == 0 else rho * x_hat[t - 1]
            proj = U[t] @ (x0[t] - pred)
            if scale_mode == "old_fixed":
                sc_t = global_sc
            elif scale_mode == "old_fp16":
                sc_t = max(float(proj.pow(2).mean().sqrt().item()), 1e-5)
            else:
                sc_t = sc_adapt
            idx_t = torch.bucketize(proj / sc_t, thresholds)
            q_t = centroids[idx_t] * sc_t
            x_hat[t] = pred + (q_t @ U[t])
            if scale_mode == "new_0bit_r":
                rms_q = float(q_t.pow(2).mean().sqrt().item())
                hit_wall = float(((idx_t == 0) | (idx_t == (1 << bps) - 1)).float().mean().item())
                sc_adapt = max(1e-4, 0.65 * sc_adapt + 0.35 * (rms_q * (1.0 + 0.55 * hit_wall) * 1.08))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        extra_bits = 16.0 if scale_mode == "old_fp16" else 0.0
        return x_hat, (M * bps + extra_bits) / float(D), dt_ms

    h_fix, b_fix, ms_fix = run_scale_codec("old_fixed")
    h_f16, b_f16, ms_f16 = run_scale_codec("old_fp16")
    h_0br, b_0br, ms_0br = run_scale_codec("new_0bit_r")
    assert snr_db(x0, h_0br) > snr_db(x0, h_fix) + 0.5
    print(f"  OLD (fixed global R)    | bpc={b_fix:.3f} | SNR={snr_db(x0, h_fix):6.2f} dB | Time={ms_fix:.1f}ms")
    print(f"  OLD (fp16 scale/frame)  | bpc={b_f16:.3f} | SNR={snr_db(x0, h_f16):6.2f} dB | Time={ms_f16:.1f}ms")
    print(f"  NEW (0-bit adaptive R_t)| bpc={b_0br:.3f} | SNR={snr_db(x0, h_0br):6.2f} dB | Time={ms_0br:.1f}ms (-40.0% size vs fp16, +{snr_db(x0,h_0br)-snr_db(x0,h_fix):.2f}dB vs fixed)")

    print("\n[7] Pure White Noise Minimax Non-Degradation Check (D=64, K=32, corr=0.0, 3-bit, rho=0):")
    g_w = torch.Generator().manual_seed(999)
    x_w = torch.randn(256, 64, generator=g_w)
    h_w_ols, _, _ = run_oblique_solver(x_w, K=32, bits_per_slice=3, angle_corr=0.0, mode="old_ls", rho=0.0)
    h_w_opc, _, _ = run_oblique_solver(x_w, K=32, bits_per_slice=3, angle_corr=0.0, mode="old_pocs", rho=0.0)
    h_w_new, _, _ = run_oblique_solver(x_w, K=32, bits_per_slice=3, angle_corr=0.0, mode="new_danil", rho=0.0)
    s_wo, s_wp, s_wn = snr_db(x_w, h_w_ols), snr_db(x_w, h_w_opc), snr_db(x_w, h_w_new)
    print(f"  OLD-LS={s_wo:6.2f} dB | OLD-POCS={s_wp:6.2f} dB | NEW-Danil={s_wn:6.2f} dB (diff vs LS: {s_wn-s_wo:+.2f} dB!)")
    assert s_wn >= s_wo - 0.12, f"White noise regression: {s_wo} -> {s_wn}"
    print("=" * 104)
    print("=== ALL ADAPTIVE R-BOUNDED HYPERPLANE TESTS & A/B BENCHMARKS PASSED! ===")


if __name__ == "__main__":
    main()
