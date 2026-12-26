"""
Review Cycle 1 — Strict Mathematical & Theorem Verification Suite for RAQ 2.0.
Tests all 12 core mathematical guarantees from THEORY_UNIVERSAL.md!
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from raq2 import (
    CausalOjaBasis,
    DiscountedHedgeSwitcher,
    KailathWebVelocityNet,
    LaminarRAQAutoencoder,
    ProgressiveRadonWeb,
    RAQ2,
    analyze_tensor,
    black_rangarajan_weight,
    convex_water_filling,
    laminar_path_elbo_terms,
    measure_trajectory_laminarity,
    orthogonal_radon_qjl_encode_decode,
    quantize_e8,
    solve_raq2_1d,
    solve_raq2_sphere,
    wyner_ziv_e8_decode_sheaf,
    wyner_ziv_e8_encode_parallel,
)
from raq2.transforms import make_rademacher_signs, rht_forward, rht_inverse


def test_1_rht_orthonormality():
    for D in (16, 48, 64, 100):
        x = torch.randn(32, D)
        signs = make_rademacher_signs(D, seed=7)
        y = rht_forward(x, signs)
        x_rec = rht_inverse(y, signs, D)
        err = float((x - x_rec).abs().max())
        norm_err = float((x.norm(dim=-1) - y.norm(dim=-1)).abs().max())
        assert err < 1e-5, f"RHT inverse failed for D={D}: {err}"
        assert norm_err < 1e-4, f"RHT norm failed for D={D}: {norm_err}"
    print("[PASS] Test 1: FWHT/RHT exact orthonormality (D=16, 48, 64, 100)")


def test_2_e8_lattice_membership_and_packing_gain():
    torch.manual_seed(0)
    x = torch.randn(5000, 8) * 3.0
    q = quantize_e8(x, step=1.0)
    # Every row must be either all-integer with even sum, or all-half-integer with even sum of (q - 0.5)
    is_int = (q - torch.round(q)).abs().max(dim=-1).values < 1e-5
    is_half = ((q - 0.5) - torch.round(q - 0.5)).abs().max(dim=-1).values < 1e-5
    assert (is_int | is_half).all(), "E8 point not in Z^8 union (Z+0.5)^8!"
    sum_int = torch.round(q[is_int]).sum(dim=-1).to(torch.long)
    assert ((sum_int & 1) == 0).all(), "E8 integer point has odd sum!"
    sum_half = torch.round(q[is_half] - 0.5).sum(dim=-1).to(torch.long)
    assert ((sum_half & 1) == 0).all(), "E8 half-integer point has odd sum!"

    # Compare MSE of E8 (unit covolume det(E8)=1!) vs Z^8 (unit covolume det(Z^8)=1!)
    mse_z8 = float((x - torch.round(x)).pow(2).mean())
    mse_e8 = float((x - q).pow(2).mean())
    gain_db = 10.0 * math.log10(mse_z8 / mse_e8)
    assert gain_db > 0.55, f"Expected E8 packing gain > 0.55 dB, got {gain_db:.3f} dB"
    print(f"[PASS] Test 2: E8 Conway-Sloane exact lattice membership & packing gain = +{gain_db:.2f} dB over Z^8!")


def test_3_exact_finite_d_unbiased_orthogonal_qjl():
    # Test at D=8 where asymptotic sqrt(pi/2) has a 3.1% bias, while alpha_D^orth has 0.00% bias!
    torch.manual_seed(123)
    D = 8
    q = torch.randn(D)
    e = torch.randn(D)
    true_ip = float((q * e).sum())
    ests = []
    for s in range(1500):
        e_hat, _, _ = orthogonal_radon_qjl_encode_decode(e.unsqueeze(0), seed=10000 + s)
        ests.append(float((q * e_hat.squeeze(0)).sum()))
    mean_ip = sum(ests) / len(ests)
    rel_bias = abs(mean_ip - true_ip) / (abs(true_ip) + 1e-8)
    assert rel_bias < 0.015, f"Finite-D QJL bias too large: {rel_bias:.4f} (true={true_ip:.4f}, est={mean_ip:.4f})"
    print(f"[PASS] Test 3: Theorem 7.1 exact finite-D (D=8) Orthogonal Radon-QJL unbiasedness (rel_bias={rel_bias*100:.2f}%)")


def test_4_black_rangarajan_duality():
    r2 = torch.linspace(0.0, 20.0, 200)
    sigma2 = 2.5
    w = black_rangarajan_weight(r2, sigma2)
    lhs = w * r2 + sigma2 * (w.sqrt() - 1.0).pow(2)
    rhs = (sigma2 * r2) / (sigma2 + r2)
    err = float((lhs - rhs).abs().max())
    assert err < 1e-5, f"Black-Rangarajan duality error: {err}"
    print(f"[PASS] Test 4: Theorem 3.1 Black-Rangarajan half-quadratic duality exact (max_err={err:.2e})")


def test_5_wyner_ziv_parallel_coset_e8():
    torch.manual_seed(42)
    T, D = 256, 16
    rho = 0.94
    x = torch.zeros(T, D)
    x[0] = torch.randn(D) * 2.0
    for t in range(1, T):
        x[t] = rho * x[t - 1] + math.sqrt(1 - rho * rho) * torch.randn(D) * 0.4

    fine_step = 0.35
    b = 3  # coarse_step = 2.8 >> innovation std ~ 0.14
    # 100% PARALLEL encoding (zero loop!)
    cosets, q_fine = wyner_ziv_e8_encode_parallel(x, fine_step=fine_step, bits_per_coord=b)
    # Sequential causal sheaf unwrapping
    x_hat = torch.zeros_like(x)
    x_hat[0] = q_fine[0]
    for t in range(1, T):
        x_hat[t] = wyner_ziv_e8_decode_sheaf(cosets[t], rho * x_hat[t - 1], fine_step=fine_step, bits_per_coord=b)
    max_diff = float((x_hat - q_fine).abs().max())
    assert max_diff < 1e-4, f"Wyner-Ziv unwrap mismatch: {max_diff}"
    print(f"[PASS] Test 5: Theorem 13.1 Wyner-Ziv 100% parallel Coset-E8 == exact fine lattice (max_diff={max_diff:.2e})")


def test_6_riemannian_sphere_preservation():
    torch.manual_seed(9)
    T, D = 128, 64
    x = torch.zeros(T, D)
    x[0] = F.normalize(torch.randn(D), dim=-1)
    for t in range(1, T):
        step = torch.randn(D) * 0.12
        step = step - (step * x[t - 1]).sum() * x[t - 1]
        x[t] = F.normalize(x[t - 1] + step, dim=-1)

    x_hat, info = solve_raq2_sphere(x, bits=2.0)
    norm_err = float((x_hat.norm(dim=-1) - 1.0).abs().max())
    cos_sim = float(F.cosine_similarity(x, x_hat, dim=-1).mean())
    assert norm_err < 1e-5, f"Sphere norm drift: {norm_err}"
    assert cos_sim > 0.94, f"Sphere cosine too low: {cos_sim}"
    print(f"[PASS] Test 6: Theorem 8.1 Riemannian S^63 exact unit norm (err={norm_err:.2e}, cos={cos_sim:.4f})")


def test_7_bibo_stability_long_context():
    torch.manual_seed(77)
    T, D = 2048, 32
    x = torch.zeros(T, D)
    x[0] = torch.randn(D)
    for t in range(1, T):
        x[t] = 0.92 * x[t - 1] + 0.39 * torch.randn(D)
    x_hat, _ = solve_raq2_1d(x, bits=2.0, order=1, basis_mode="dct")
    err = (x - x_hat).pow(2).mean(dim=-1)
    early = float(err[64:512].mean())
    late = float(err[-512:].mean())
    ratio = late / max(early, 1e-8)
    assert ratio < 1.35, f"BIBO drift detected! early={early:.4f}, late={late:.4f}, ratio={ratio:.2f}"
    print(f"[PASS] Test 7: Theorem 9.3 BIBO stability on T=2048 (early_mse={early:.4f}, late_mse={late:.4f}, ratio={ratio:.2f})")


def test_8_causal_oja_zero_overhead_sync():
    torch.manual_seed(5)
    enc = CausalOjaBasis(D=32, rank=6)
    dec = CausalOjaBasis(D=32, rank=6)
    for _ in range(100):
        delta_hat = torch.randn(32)
        enc.update(delta_hat)
        dec.update(delta_hat)
    sync_err = float((enc.Phi - dec.Phi).abs().max())
    ortho_err = float((enc.Phi.T @ enc.Phi - torch.eye(6)).abs().max())
    assert sync_err == 0.0, f"Oja sync mismatch: {sync_err}"
    assert ortho_err < 1e-5, f"Oja orthogonality drift: {ortho_err}"
    print(f"[PASS] Test 8: Causal Zero-Overhead Oja Basis exact sync (sync_err=0.0, ortho_err={ortho_err:.2e})")


def test_9_meta_controller_auto_detection():
    torch.manual_seed(11)
    # 1. White noise -> unordered_isotropic + wht
    p_noise = analyze_tensor(torch.randn(256, 32))
    assert p_noise.topology == "unordered_isotropic" and p_noise.basis_mode == "wht", f"Bad noise detect: {p_noise}"
    # 2. 2D smooth image -> 2d_membrane
    y, x = torch.meshgrid(torch.linspace(0, 1, 16), torch.linspace(0, 1, 16), indexing="ij")
    img_g = torch.stack([torch.sin(3 * x + 2 * y + 0.1 * k) for k in range(16)], dim=-1)
    p_img = analyze_tensor(img_g)
    assert p_img.topology == "2d_membrane", f"Bad 2D detect: {p_img}"
    # 3. 3D video -> 3d_video
    vid = torch.stack([img_g * (1.0 - 0.03 * t) for t in range(8)], dim=0)
    p_vid = analyze_tensor(vid)
    assert p_vid.topology == "3d_video", f"Bad 3D detect: {p_vid}"
    # 4. Hypersphere -> sphere
    sph = torch.zeros(128, 32)
    sph[0] = F.normalize(torch.randn(32), dim=-1)
    for t in range(1, 128):
        sph[t] = F.normalize(sph[t - 1] + 0.1 * torch.randn(32), dim=-1)
    p_sph = analyze_tensor(sph)
    assert p_sph.topology == "sphere", f"Bad sphere detect: {p_sph}"
    print("[PASS] Test 9: Meta-Controller auto-detects Noise/WHT, 2D Membrane, 3D Video, and Sphere S^(D-1)")


def test_10_minimax_non_dominance_white_noise():
    torch.manual_seed(99)
    x = torch.randn(512, 64)
    raq_hat, info = RAQ2().quantize(x, bits=2.0)
    mse_raq = float((x - raq_hat).pow(2).mean())
    # Theoretical 2-bit Gaussian Lloyd-Max unit-var MSE is 0.1175
    assert mse_raq < 0.14, f"White noise MSE too high: {mse_raq:.4f} (info={info})"
    print(f"[PASS] Test 10: Theorem 9.2 Minimax non-dominance on white noise (MSE={mse_raq:.4f} vs 0.1175 opt, mode={info['detected_topology']}/{info['detected_basis']})")


def test_11_w2_perception_distortion_frontier():
    torch.manual_seed(21)
    x = torch.randn(256, 32)
    x0, _ = solve_raq2_1d(x, bits=1.5, basis_mode="dct", dist="gaussian", w2_alpha=0.0)
    x1, _ = solve_raq2_1d(x, bits=1.5, basis_mode="dct", dist="gaussian", w2_alpha=1.0)
    var_x = float(x.var())
    var_0 = float(x0.var())
    var_1 = float(x1.var())
    mse_0 = float((x - x0).pow(2).mean())
    mse_1 = float((x - x1).pow(2).mean())
    assert abs(var_1 - var_x) < abs(var_0 - var_x) or var_1 > var_0, "W2 alpha=1 should restore variance!"
    assert mse_1 < 2.15 * mse_0, f"W2 MSE blowup: {mse_1:.4f} vs {mse_0:.4f}"
    print(f"[PASS] Test 11: Theorem 14.1 W2 frontier (var: true={var_x:.3f}, a=0:{var_0:.3f}, a=1:{var_1:.3f} | mse ratio={mse_1/mse_0:.2f}x)")


def test_12_discounted_hedge_switcher():
    h = DiscountedHedgeSwitcher(["sheaf_pca", "dct", "wht_noise"], eta=2.0, gamma=0.80)
    for _ in range(15):
        h.update({"sheaf_pca": 0.1, "dct": 0.5, "wht_noise": 0.9})
    assert h.best_expert() == "sheaf_pca"
    for _ in range(10):
        h.update({"sheaf_pca": 0.95, "dct": 0.7, "wht_noise": 0.1})
    assert h.best_expert() == "wht_noise", f"Hedge failed to switch: {h.best_expert()}"
    print("[PASS] Test 12: Theorem 17.1 Discounted Hedge switches cleanly within <=10 steps on regime shift!")


def test_13_laminar_path_immse_exact_identity():
    """
    Verifies Theorem 2 (Exact Path-Space I-MMSE + s_min Prior Identity):
      1. At `s_min == 0.0`, `loss_prior` vanishes identically (`0.0`).
      2. For `E ~ N(0, diag(lam))`, under the exact linear Bayes velocity predictor
         `f*(Z_s, s) = ((lam - 1) * sqrt(1 - e^-s) * e^(-s/2) / (e^-s + (1 - e^-s)*lam)) * Z_s`?
         Even simpler: `E[E | Z_s] = (alpha_s * lam / (alpha_s^2 * lam + sigma_s^2)) * Z_s`
         and `E[r_s | Z_s] = (E[E | Z_s] - alpha_s * Z_s) / sigma_s`, the integrated I-MMSE loss
         `(s_max / 2) E[||r_s - E[r_s | Z_s]||^2]` equals the exact mutual information
         `I(E; Z_{s_max}) = 0.5 * sum_k ln(1 + (exp(s_max) - 1) * lam_k)`!
    """
    torch.manual_seed(2026)
    D = 12
    s_max = 2.4
    lam = torch.linspace(0.25, 2.25, D)
    e_samples = torch.randn(6000, D) * lam.sqrt().unsqueeze(0)

    vnet = KailathWebVelocityNet(d_lat=D, d_hidden=32)
    _, prior_zero, _ = laminar_path_elbo_terms(e_samples[:64], vnet, s_min=0.0, s_max=s_max)
    assert float(prior_zero.abs().item()) == 0.0, f"Expected exact 0 prior at s_min=0, got {prior_zero.item()}"

    # Exact Bayes denoiser subclass to verify the analytical Guo-Shamai-Verdu I-MMSE integral
    class ExactBayesVelocity(torch.nn.Module):
        def forward(self, z_s, s, c_web=None, e_prev=None):
            a = torch.sqrt((1.0 - torch.exp(-s)).clamp(min=1e-8))
            sig = torch.exp(-0.5 * s)
            e_bayes = (a * lam / (a * a * lam + sig * sig)) * z_s
            return (e_bayes - a * z_s) / sig.clamp(min=1e-6)

    loss_diff_bayes, _, _ = laminar_path_elbo_terms(
        e_samples,
        predictor=ExactBayesVelocity(),
        s_min=0.0,
        s_max=s_max,
        n_snr_bins=16,
        use_self_cond=False,
    )
    exact_mi = float((0.5 * torch.log(1.0 + (math.exp(s_max) - 1.0) * lam)).sum().item())
    rel_err = abs(float(loss_diff_bayes.item()) - exact_mi) / exact_mi
    assert rel_err < 0.025, f"I-MMSE integral mismatch: got {loss_diff_bayes.item():.4f} vs exact {exact_mi:.4f}"
    print(
        f"[PASS] Test 13: Exact Path-Space I-MMSE Identity (MC={loss_diff_bayes.item():.3f} vs "
        f"analytical I(E;Z)={exact_mi:.3f} nats, rel_err={rel_err*100:.2f}%, prior(s_min=0)=0.0)"
    )


def test_14_progressive_radon_web_zero_slice_waterfilling():
    """
    Verifies `ProgressiveRadonWeb`:
      1. Predictable laminar segments automatically allocate **0 Radon slices (0 bits!)**,
         while sharp jumps allocate active Radon hyperplanes.
      2. Progressive prefix truncation `k = 1 < 2 < 4 < 8` reduces MSE monotonically with straight laminar path!
    """
    torch.manual_seed(314)
    T, D = 96, 16
    x = torch.zeros(T, D)
    cur = torch.randn(D) * 1.4
    for t in range(T):
        if t in (24, 52, 76):
            # Sharp regime jump / attack!
            cur = torch.randn(D) * 1.8
        else:
            # Smooth laminar drift
            cur = 0.96 * cur + 0.03 * torch.randn(D)
        x[t] = cur

    raq = RAQ2()
    pkt = raq.encode_progressive_web(x, max_slices=8, bits_per_slice=4, s_min=0.08, adaptive_waterfill=True)
    x_full, info_full = raq.decode_progressive_web(pkt)
    zero_frac = info_full["zero_slice_node_fraction"]
    jump_slices = float(pkt.slice_counts[0, [24, 52, 76]].to(torch.float32).mean().item())
    smooth_slices = float(pkt.slice_counts[0, [10, 11, 12, 40, 41, 42]].to(torch.float32).mean().item())

    assert zero_frac > 0.45, f"Expected >45% predictable nodes to waterfill to 0 slices, got {zero_frac:.2%}"
    assert jump_slices > smooth_slices + 3.0, f"Expected jumps ({jump_slices}) >> smooth ({smooth_slices}) slices"

    # Check strictly monotonic progressive refinement across k = 1, 2, 4, 8 on fixed-rate packet
    pkt_prog = raq.encode_progressive_web(x, max_slices=8, bits_per_slice=4, s_min=0.0, adaptive_waterfill=False)
    mses = []
    recs = []
    for k in (1, 2, 4, 8):
        xk, _ = raq.decode_progressive_web(pkt_prog, active_slices=k)
        recs.append(xk)
        mses.append(float((x - xk).pow(2).mean().item()))
    assert mses[0] > mses[1] > mses[2] > mses[3], f"Progressive Radon slices not monotonic: {mses}"

    # Orthogonal Radon slices obey Pythagorean Orthogonality: ||x_8 - x_1||^2 ≈ sum ||Delta_k||^2 (zero backtracking!)
    rec_stack = torch.stack(recs, dim=0)
    diffs = rec_stack[1:] - rec_stack[:-1]
    sum_sq_steps = float(diffs.pow(2).sum().item())
    net_sq_disp = float((rec_stack[-1] - rec_stack[0]).pow(2).sum().item())
    pyth_eff = net_sq_disp / max(sum_sq_steps, 1e-8)
    assert pyth_eff > 0.78, f"Expected orthogonal Radon Pythagorean efficiency > 0.78 (no backtracking), got {pyth_eff:.3f}"
    print(
        f"[PASS] Test 14: ProgressiveRadonWeb s_min-waterfilling (zero_slice_nodes={zero_frac*100:.1f}%, "
        f"jump_slices={jump_slices:.1f} vs smooth={smooth_slices:.1f}) & progressive MSE={[round(m,4) for m in mses]} "
        f"(Pythagorean_orth_eff={pyth_eff:.3f})"
    )


def test_15_laminar_vs_endpoint_autoencoder_benchmark():
    """
    Head-to-head fair benchmark (same architecture, same seed, same optimizer & steps):
      - `LaminarRAQAutoencoder(laminar=True)` (Path-Space Trajectory Penalty + s_min Waterfilling)
      - `LaminarRAQAutoencoder(laminar=False)` (Endpoint-Only Loss + Static L2 Regularizer)
    Verifies that Laminar-RAQ beats Endpoint-Only on low-bitrate 1-slice & 2-slice progressive
    reconstruction AND learns automatic variational power waterfilling on branching surprises!
    """
    torch.manual_seed(777)
    D_IN, D_LAT, T = 16, 8, 20
    g_man = torch.Generator().manual_seed(777)
    proj_true = torch.randn(4, D_IN, generator=g_man) * 0.50
    mode_spectrum = torch.tensor([1.00, 0.42, 0.20, 0.10])  # realistic 1/f anisotropic signal spectrum!

    def make_dataset(n_seq: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        xs = torch.zeros(n_seq, T, D_IN)
        is_jump = torch.zeros(n_seq, T, dtype=torch.bool)
        for b in range(n_seq):
            z = torch.zeros(4)
            for t in range(T):
                if t in (0, 10):
                    z = z + torch.randn(4, generator=g) * mode_spectrum * 0.85
                    is_jump[b, t] = True
                else:
                    z = 0.96 * z + torch.randn(4, generator=g) * mode_spectrum * 0.08
                xs[b, t] = torch.tanh(z) @ proj_true
        return xs, is_jump

    x_train, _ = make_dataset(96, seed=101)
    x_test, jump_mask = make_dataset(48, seed=202)

    torch.manual_seed(555)
    base_init = LaminarRAQAutoencoder(
        d_in=D_IN,
        d_lat=D_LAT,
        d_hidden=48,
        max_slices=6,
        bits_per_slice=4,
        s_min=0.08,
        s_max=2.6,
        web_tension=0.78,
        seed=2026,
    ).state_dict()

    def train_variant(use_laminar: bool) -> LaminarRAQAutoencoder:
        torch.manual_seed(555)
        model = LaminarRAQAutoencoder(
            d_in=D_IN,
            d_lat=D_LAT,
            d_hidden=48,
            max_slices=6,
            bits_per_slice=4,
            s_min=0.08,
            s_max=2.6,
            web_tension=0.78,
            seed=2026,
        )
        model.load_state_dict({k: v.clone() for k, v in base_init.items()})
        opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-4)
        g_batch = torch.Generator().manual_seed(999)
        for step in range(1, 131):
            idx = torch.randint(0, x_train.shape[0], (48,), generator=g_batch)
            xb = x_train[idx]
            ramp = min(1.0, step / 20.0)
            loss, _ = model.compute_loss(xb, laminar=use_laminar, grad_ramp=ramp)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        return model.eval()

    m_end = train_variant(use_laminar=False)
    m_lam = train_variant(use_laminar=True)

    with torch.no_grad():
        mse_end_1 = float(F.mse_loss(m_end.reconstruct_at_slices(x_test, 1), x_test).item())
        mse_lam_1 = float(F.mse_loss(m_lam.reconstruct_at_slices(x_test, 1), x_test).item())
        mse_end_2 = float(F.mse_loss(m_end.reconstruct_at_slices(x_test, 2), x_test).item())
        mse_lam_2 = float(F.mse_loss(m_lam.reconstruct_at_slices(x_test, 2), x_test).item())
        mse_lam_6 = float(F.mse_loss(m_lam.reconstruct_at_slices(x_test, 6), x_test).item())

        # Check closed-loop variational power waterfilling & Angular Heun trajectory laminarity on `m_lam`
        e_lam = m_lam.encoder(x_test)
        _, c_web = m_lam.quantize_radon_prefix_ste(e_lam, 6)
        innov = (e_lam - c_web).pow(2).mean(dim=-1).sqrt()
        jump_pwr = float(innov[jump_mask].mean().item())
        smooth_pwr = float(innov[~jump_mask].mean().item())

        _, heun_path = m_lam.velocity_net.sample_angular_heun(
            c_web[:8, :8, :],
            s_min=m_lam.s_min,
            s_max=m_lam.s_max,
            steps=10,
            return_path=True,
        )
        heun_lam = measure_trajectory_laminarity(heun_path)

    assert mse_lam_1 < mse_end_1 * 0.90, f"Expected Laminar 1-slice MSE ({mse_lam_1:.4f}) < 0.90 * Endpoint ({mse_end_1:.4f})"
    assert mse_lam_2 < mse_end_2 * 0.92, f"Expected Laminar 2-slice MSE ({mse_lam_2:.4f}) < 0.92 * Endpoint ({mse_end_2:.4f})"
    assert jump_pwr > smooth_pwr * 1.8, f"Expected waterfilling jump_pwr ({jump_pwr:.3f}) > 1.8x smooth_pwr ({smooth_pwr:.3f})"
    print(
        f"[PASS] Test 15: Laminar-RAQ beats Endpoint-Only at low bitrate "
        f"(1-slice MSE: {mse_lam_1:.4f} vs {mse_end_1:.4f}, 2-slice: {mse_lam_2:.4f} vs {mse_end_2:.4f} | "
        f"waterfill jump/smooth={jump_pwr/max(smooth_pwr,1e-6):.2f}x | Heun straightness={heun_lam['straightness']:.3f})"
    )


if __name__ == "__main__":
    test_1_rht_orthonormality()
    test_2_e8_lattice_membership_and_packing_gain()
    test_3_exact_finite_d_unbiased_orthogonal_qjl()
    test_4_black_rangarajan_duality()
    test_5_wyner_ziv_parallel_coset_e8()
    test_6_riemannian_sphere_preservation()
    test_7_bibo_stability_long_context()
    test_8_causal_oja_zero_overhead_sync()
    test_9_meta_controller_auto_detection()
    test_10_minimax_non_dominance_white_noise()
    test_11_w2_perception_distortion_frontier()
    test_12_discounted_hedge_switcher()
    test_13_laminar_path_immse_exact_identity()
    test_14_progressive_radon_web_zero_slice_waterfilling()
    test_15_laminar_vs_endpoint_autoencoder_benchmark()
    print("\n=== ALL 15 MATHEMATICAL & LAMINAR-RAQ THEOREM TESTS PASSED! ===")
