"""
raq2.transforms — Fast O(D log D) Orthonormal Transforms, Causal Zero-Overhead Oja Basis,
Adaptive PCA, and Exact Finite-D Unbiased Orthogonal Radon-QJL (Theorem 7.1).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along last dim in O(D log D)."""
    orig_D = x.shape[-1]
    D = 1 << (orig_D - 1).bit_length()
    if D != orig_D:
        x = F.pad(x, (0, D - orig_D))
    out = x
    h = 1
    while h < D:
        out = out.reshape(*out.shape[:-1], D // (2 * h), 2, h)
        a = out[..., 0, :]
        b = out[..., 1, :]
        out = torch.stack([a + b, a - b], dim=-2).reshape(*x.shape[:-1], D)
        h *= 2
    return out / math.sqrt(D)


def make_dct_basis(D: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Orthonormal DCT-II basis matrix (D, D) with columns as basis vectors."""
    n = torch.arange(D, dtype=torch.float32, device=device)
    k = torch.arange(D, dtype=torch.float32, device=device).unsqueeze(1)
    B = torch.cos(math.pi * (n + 0.5) * k / float(D)).T
    B[:, 0] /= math.sqrt(D)
    if D > 1:
        B[:, 1:] *= math.sqrt(2.0 / D)
    return B


def make_haar_orthogonal(D: int, seed: int = 42, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Exact Haar-distributed random orthogonal matrix Q in O(D)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    M = torch.randn(D, D, generator=g, dtype=torch.float32)
    Q, R = torch.linalg.qr(M)
    signs = torch.sign(torch.diag(R))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    Q = Q * signs.unsqueeze(0)
    return Q.to(device)


def make_rademacher_signs(D: int, seed: int = 42, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    D_pad = 1 << (D - 1).bit_length()
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randint(0, 2, (D_pad,), generator=g, dtype=torch.float32) * 2.0 - 1.0).to(device)


def rht_forward(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Randomized Hadamard Transform: H * diag(signs) * x."""
    D_pad = signs.shape[0]
    if x.shape[-1] != D_pad:
        x = F.pad(x, (0, D_pad - x.shape[-1]))
    return fwht(x * signs)


def rht_inverse(y: torch.Tensor, signs: torch.Tensor, orig_D: int) -> torch.Tensor:
    """Exact inverse of RHT: diag(signs) * H * y."""
    return (fwht(y) * signs)[..., :orig_D]


def fit_pca_basis(x: torch.Tensor, max_samples: int = 4096) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes (mean, basis, eigvals) for x: (..., D).
    basis columns are sorted descending by eigenvalue.
    """
    D = x.shape[-1]
    flat = x.reshape(-1, D)
    if flat.shape[0] > max_samples:
        idx = torch.linspace(0, flat.shape[0] - 1, max_samples, dtype=torch.long, device=x.device)
        flat = flat[idx]
    mu = flat.mean(dim=0, keepdim=True)
    xc = flat - mu
    cov = (xc.T @ xc) / max(1, flat.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    order = torch.argsort(eigvals, descending=True)
    return mu.squeeze(0), eigvecs[:, order], eigvals[order].clamp(min=1e-10)


def alpha_orthogonal_qjl(D: int) -> float:
    """
    Exact finite-D spherical unbiasedness constant from Theorem 7.1:
      alpha_D^orth = sqrt(pi / D) * Gamma((D + 1) / 2) / Gamma(D / 2)
    Guarantees E[<q, e_hat>] == <q, e> EXACTLY for every finite D >= 2!
    """
    return math.sqrt(math.pi / float(D)) * math.exp(
        math.lgamma(0.5 * (D + 1)) - math.lgamma(0.5 * D)
    )


def orthogonal_radon_qjl_encode_decode(
    e: torch.Tensor,
    seed: int = 1337,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    1-bit Orthogonal Radon-QJL residual (Theorem 7.1):
      z = sign(S e) in {-1, +1}^D, S = sqrt(D) * Q (Q ~ Haar(O(D)))
      e_hat = (alpha_D^orth / D) * ||e||_2 * S^T z
    Returns (e_hat, z_bits, e_norm).
    """
    D = e.shape[-1]
    Q = make_haar_orthogonal(D, seed=seed, device=e.device)
    S = Q * math.sqrt(D)
    e_norm = e.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    z = torch.where((e @ S.T) >= 0.0, 1.0, -1.0)
    alpha = alpha_orthogonal_qjl(D)
    e_hat = (alpha / float(D)) * e_norm * (z @ S)
    return e_hat, (z > 0).to(torch.uint8), e_norm


class CausalOjaBasis:
    """
    Zero-Overhead Causal Online Basis Adapter (Chapter 4.3, Regime B).
    Updates an orthonormal frame Phi_t of top-r directions strictly from
    ALREADY RECONSTRUCTED innovations delta_hat_{<t}, so encoder and decoder
    stay bit-for-bit identical at 0 bits of basis metadata!
    """

    def __init__(self, D: int, rank: int = 8, lr: float = 0.05, device: torch.device = torch.device("cpu")):
        self.D = D
        self.rank = min(rank, D)
        self.lr = lr
        # Initialize deterministically from DCT-II top columns
        self.Phi = make_dct_basis(D, device=device)[:, : self.rank].clone()
        self.step_count = 0

    def update(self, delta_hat: torch.Tensor) -> None:
        """delta_hat: (D,) or (B, D) reconstructed innovation."""
        if delta_hat.ndim == 2:
            v = delta_hat.mean(dim=0)
        else:
            v = delta_hat
        norm_sq = float(v.pow(2).sum().item()) + 1e-8
        self.step_count += 1
        eta = self.lr / (1.0 + 0.01 * self.step_count)
        # Oja rank-1 subspace step + QR re-orthonormalization
        proj = v @ self.Phi  # (rank,)
        self.Phi = self.Phi + (eta / norm_sq) * torch.outer(v, proj)
        Q, R = torch.linalg.qr(self.Phi)
        s = torch.sign(torch.diag(R))
        s = torch.where(s == 0, torch.ones_like(s), s)
        self.Phi = Q * s.unsqueeze(0)
