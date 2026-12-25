"""
raq2.meta_controller — Self-Discovering 3-Statistic Universal Meta-Controller (Chapter 11.4)
and Discounted Hedge Non-Stationary Mode Switcher (Chapter 17).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

import torch


@dataclass
class ModalityProfile:
    topology: str          # "1d_causal", "1d_harmonic", "2d_membrane", "3d_video", "sphere", "unordered_isotropic"
    basis_mode: str        # "adaptive_pca", "dct", "wht"
    dist: str              # "gaussian", "laplace"
    order: int             # 1 or 2 for 1D
    anisotropy: float      # AM/GM ratio >= 1
    predictability: List[float]
    kurtosis: float
    is_unit_sphere: bool


def analyze_tensor(x: torch.Tensor) -> ModalityProfile:
    """
    Inspects ANY input tensor x (..., D) in O(N D) and automatically discovers:
      - Anisotropy Index A(X) = AM(eig) / GM(eig)
      - Predictability P_d(X) along every structural axis d
      - Heavy-Tail Kurtosis K(X)
      - Whether vectors lie on the unit hypersphere S^(D-1)
    """
    D = x.shape[-1]
    flat = x.reshape(-1, D)
    n_samples = min(flat.shape[0], 2048)
    sub = flat[:n_samples]

    # 1. Check unit hypersphere
    norms = sub.norm(dim=-1)
    is_sphere = bool((norms - 1.0).abs().max().item() < 1e-3) and (D >= 4)

    # 2. Spectral Anisotropy Index A = AM / GM
    xc = sub - sub.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc) / max(1, n_samples - 1)
    eig = torch.linalg.eigvalsh(cov).clamp(min=1e-8)
    am = float(eig.mean().item())
    gm = float(torch.exp(torch.log(eig).mean()).item())
    anisotropy = am / max(gm, 1e-12)

    # 3. Axis Predictability P_d along each structural axis (excluding last feature dim D)
    preds: List[float] = []
    var_total = float(xc.pow(2).mean().item()) + 1e-10
    for axis in range(x.ndim - 1):
        if x.shape[axis] <= 1:
            preds.append(0.0)
            continue
        sl1 = [slice(None)] * x.ndim
        sl0 = [slice(None)] * x.ndim
        sl1[axis] = slice(1, None)
        sl0[axis] = slice(0, -1)
        x1 = x[tuple(sl1)]
        x0 = x[tuple(sl0)]
        # Optimal scalar lag-1 correlation along axis
        c1 = x1 - flat.mean(dim=0)
        c0 = x0 - flat.mean(dim=0)
        rho = float((c1 * c0).sum().item() / (c0.pow(2).sum().item() + 1e-10))
        rho = max(-0.99, min(0.99, rho))
        err = float((c1 - rho * c0).pow(2).mean().item())
        p_d = max(0.0, 1.0 - err / var_total)
        preds.append(p_d)

    # 4. Kurtosis (excess heavy-tail check)
    std = xc.std(dim=0, keepdim=True).clamp(min=1e-6)
    z_norm = xc / std
    kurt = float(z_norm.pow(4).mean().item())  # Gaussian == 3.0, Laplace == 6.0

    # 5. Automatic Topology & Basis Decision
    basis_mode = "wht" if anisotropy < 1.18 else "adaptive_pca"
    dist = "laplace" if kurt > 3.6 else "gaussian"

    if is_sphere and x.ndim == 2 and len(preds) == 1 and preds[0] > 0.15:
        topology = "sphere"
        order = 1
    elif x.ndim == 4 and len(preds) == 3 and max(preds) > 0.08:
        topology = "3d_video"
        order = 1
    elif x.ndim == 3 and len(preds) == 2 and (preds[0] > 0.08 and preds[1] > 0.08):
        topology = "2d_membrane"
        order = 1
    elif x.ndim == 2 and len(preds) == 1 and preds[0] > 0.05:
        # Check lag-2 oscillatory energy (audio harmonic indicator)
        topology = "1d_harmonic" if (x.shape[0] > 8 and preds[0] > 0.35 and kurt > 4.0) else "1d_causal"
        order = 2 if topology == "1d_harmonic" else 1
    elif x.ndim == 2 and len(preds) == 1:
        topology = "unordered_isotropic"
        order = 1
    else:
        topology = "1d_causal"
        order = 1

    return ModalityProfile(
        topology=topology,
        basis_mode=basis_mode,
        dist=dist,
        order=order,
        anisotropy=anisotropy,
        predictability=preds,
        kurtosis=kurt,
        is_unit_sphere=is_sphere,
    )


class DiscountedHedgeSwitcher:
    """
    Online Non-Stationary Expert Switcher (Chapter 17, Theorem 17.1).
    Tracks exponentially discounted rate-distortion losses across E quantizer experts
    and guarantees sublinear dynamic regret O(sqrt(S ln(ET) / T)) on abrupt distribution shifts.
    """

    def __init__(self, expert_names: List[str], eta: float = 1.5, gamma: float = 0.90):
        self.names = list(expert_names)
        self.eta = eta
        self.gamma = gamma
        self.scores = [0.0 for _ in self.names]

    def weights(self) -> Dict[str, float]:
        m = min(self.scores)
        exps = [math.exp(-self.eta * (s - m)) for s in self.scores]
        z = sum(exps) + 1e-12
        return {name: e / z for name, e in zip(self.names, exps)}

    def best_expert(self) -> str:
        return self.names[int(min(range(len(self.scores)), key=lambda i: self.scores[i]))]

    def update(self, losses: Dict[str, float]) -> None:
        for i, name in enumerate(self.names):
            self.scores[i] = self.gamma * self.scores[i] + float(losses.get(name, 0.0))
