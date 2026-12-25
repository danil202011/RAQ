"""
raq2.codebooks — Optimal 1D Lloyd-Max, Conway-Sloane E8 Lattice Quantizer,
and Exact Convex Rate-Distortion Water-Filling.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch


_LLOYD_CACHE: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor, float]] = {}


def get_lloyd_max(
    bits: int,
    dist: str = "gaussian",
    n_iter: int = 100,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Returns (centroids, thresholds, unit_var_mse) for exact 1D Lloyd-Max
    on unit-variance Gaussian N(0, 1) or Laplace(0, 1/sqrt(2)).
    """
    if bits <= 0:
        return (
            torch.zeros(1, dtype=torch.float32, device=device),
            torch.empty(0, dtype=torch.float32, device=device),
            1.0,
        )

    key = (dist, bits)
    if key in _LLOYD_CACHE:
        c, t, mse = _LLOYD_CACHE[key]
        return c.to(device), t.to(device), mse

    K = 1 << bits
    grid = np.linspace(-9.0, 9.0, 45001, dtype=np.float64)
    if dist == "gaussian":
        pdf = np.exp(-0.5 * grid * grid) / math.sqrt(2.0 * math.pi)
    elif dist == "laplace":
        b = 1.0 / math.sqrt(2.0)
        pdf = np.exp(-np.abs(grid) / b) / (2.0 * b)
    else:
        raise ValueError(f"Unsupported distribution: {dist}")
    pdf /= pdf.sum()

    if K == 2:
        c = np.array([-0.8, 0.8], dtype=np.float64)
    else:
        c = np.linspace(-2.4, 2.4, K, dtype=np.float64)

    for _ in range(n_iter):
        thresh = 0.5 * (c[:-1] + c[1:])
        idx = np.searchsorted(thresh, grid)
        new_c = np.empty_like(c)
        for k in range(K):
            m = idx == k
            w = pdf[m].sum()
            new_c[k] = (grid[m] * pdf[m]).sum() / w if w > 1e-15 else c[k]
        c = new_c

    thresh = 0.5 * (c[:-1] + c[1:])
    idx = np.searchsorted(thresh, grid)
    mse = float(np.sum(pdf * (grid - c[idx]) ** 2))
    c_t = torch.tensor(c, dtype=torch.float32)
    t_t = torch.tensor(thresh, dtype=torch.float32)
    _LLOYD_CACHE[key] = (c_t, t_t, mse)
    return c_t.to(device), t_t.to(device), mse


def lloyd_quantize(
    x: torch.Tensor,
    bits: int,
    scale: torch.Tensor | float = 1.0,
    dist: str = "gaussian",
) -> Tuple[torch.Tensor, torch.Tensor]:
    if bits <= 0:
        return torch.zeros_like(x), torch.zeros_like(x, dtype=torch.long)
    c, t, _ = get_lloyd_max(bits, dist=dist, device=x.device)
    if isinstance(scale, torch.Tensor):
        s = scale.clamp(min=1e-8)
    else:
        s = max(float(scale), 1e-8)
    idx = torch.bucketize(x / s, t)
    return c[idx] * s, idx


def get_distortion_curve(dist: str = "gaussian", max_bits: int = 6) -> List[float]:
    """Exact unit-variance MSE d(b) for b = 0..max_bits."""
    return [get_lloyd_max(b, dist=dist)[2] for b in range(max_bits + 1)]


def convex_water_filling(
    variances: torch.Tensor,
    target_avg_bits: float,
    dist: str = "gaussian",
    max_bits: int = 6,
    weights: torch.Tensor | None = None,
) -> List[int]:
    """
    Exact discrete greedy convex Rate-Distortion Water-Filling using the TRUE
    Lloyd-Max distortion curve d(b) (accurate down to sub-bit rates R = 0.1!).
    Minimizes sum_j w_j * var_j * d(b_j) subject to (1/D) sum_j b_j <= target_avg_bits.
    """
    D = variances.numel()
    budget = max(0, int(round(target_avg_bits * D)))
    d_curve = get_distortion_curve(dist=dist, max_bits=max_bits)
    v = variances.detach().cpu().numpy().astype(np.float64)
    v = np.maximum(v, 1e-12)
    if weights is not None:
        v = v * weights.detach().cpu().numpy().astype(np.float64)

    b = [0] * D
    # Precompute marginal gains: v_j * (d(b_j) - d(b_j + 1))
    gains = np.array([v[j] * (d_curve[0] - d_curve[1]) for j in range(D)], dtype=np.float64)
    for _ in range(budget):
        j = int(np.argmax(gains))
        if gains[j] <= 0.0:
            break
        b[j] += 1
        if b[j] < max_bits:
            gains[j] = v[j] * (d_curve[b[j]] - d_curve[b[j] + 1])
        else:
            gains[j] = -1.0
    return b


# ---------------------------------------------------------------------------
# Conway-Sloane O(8) Nearest-Point Quantizer for the E8 Lattice!
# E8 = D8 union (D8 + 1/2), where D8 = {z in Z^8 : sum(z) is even}.
# ---------------------------------------------------------------------------

def _quantize_d8(x: torch.Tensor) -> torch.Tensor:
    """Exact nearest-neighbor in D8 = {z in Z^8 : sum(z) is even}. x: (..., 8)."""
    z = torch.round(x)
    # Check parity of sum along last dim
    odd = (z.sum(dim=-1).to(torch.long) & 1).bool()  # (...)
    if odd.any():
        # Flip the coordinate with largest |x - z| toward x
        diff = x - z
        idx = diff.abs().argmax(dim=-1, keepdim=True)  # (..., 1)
        step = torch.where(diff.gather(-1, idx) >= 0, 1.0, -1.0)
        z_fix = z.clone()
        z_fix.scatter_add_(-1, idx, step)
        z = torch.where(odd.unsqueeze(-1), z_fix, z)
    return z


def quantize_e8(x: torch.Tensor, step: torch.Tensor | float = 1.0) -> torch.Tensor:
    """
    Exact Conway-Sloane O(8) nearest-point quantizer in the E8 lattice (scaled by `step`).
    x: (..., 8*M) — processes all 8D blocks in parallel!
    """
    orig_shape = x.shape
    D = orig_shape[-1]
    pad = (8 - (D % 8)) % 8
    if pad > 0:
        x = torch.nn.functional.pad(x, (0, pad))
    if isinstance(step, torch.Tensor):
        s = step.clamp(min=1e-8)
        if pad > 0 and s.shape[-1] == D:
            s = torch.nn.functional.pad(s, (0, pad), value=1.0)
    else:
        s = max(float(step), 1e-8)

    xn = (x / s).reshape(*orig_shape[:-1], -1, 8)
    c1 = _quantize_d8(xn)
    c2 = _quantize_d8(xn - 0.5) + 0.5
    d1 = (xn - c1).pow(2).sum(dim=-1, keepdim=True)
    d2 = (xn - c2).pow(2).sum(dim=-1, keepdim=True)
    q = torch.where(d1 <= d2, c1, c2).reshape(*orig_shape[:-1], D + pad)
    out = q * s
    return out[..., :D]


def shannon_entropy_bits(indices: torch.Tensor) -> float:
    flat = indices.reshape(-1).to(torch.long)
    if flat.numel() == 0:
        return 0.0
    _, counts = torch.unique(flat, return_counts=True)
    p = counts.float() / float(flat.numel())
    return float(-(p * torch.log2(p.clamp(min=1e-12))).sum().item())
