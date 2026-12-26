"""
raq2.codec — High-Level Universal RAQ 2.0 Interface.

One unified entry point `RAQ2.quantize(x, bits=...)` that automatically adapts to:
  - 1D Audio / Speech (2nd-order harmonic string + GSM scale)
  - 1D Text / LLM KV-Cache (Causal Kalman-Radon + optional 1-bit unbiased Radon-QJL)
  - 2D Images (Edge-Adaptive Elastic Membrane)
  - 3D Video (Space-Time Sheaf + Variational Scene-Cut Gate)
  - Curved Hypersphere S^(D-1) (Riemannian Tangent-Space RAQ)
  - Unordered / White-Noise Vectors (Minimax-Optimal WHT fallback == TurboQuant)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from .laminar import ProgressiveRadonWeb, RadonWebPacket
from .meta_controller import ModalityProfile, analyze_tensor
from .solvers import (
    solve_raq2_1d,
    solve_raq2_2d,
    solve_raq2_3d_video,
    solve_raq2_kv_batched,
    solve_raq2_sphere,
)


@dataclass
class RAQ2Config:
    bits: float = 2.0
    unbiased_qjl: bool = False
    bidirectional_rts: bool = False
    w2_alpha: float = 0.0
    force_topology: Optional[str] = None
    force_basis: Optional[str] = None
    seed: int = 2026


class RAQ2:
    """Universal Adaptive RAQ 2.0 Quantizer."""

    def __init__(self, config: Optional[RAQ2Config] = None):
        self.config = config or RAQ2Config()

    def quantize(
        self,
        x: torch.Tensor,
        bits: Optional[float] = None,
        unbiased_qjl: Optional[bool] = None,
        bidirectional_rts: Optional[bool] = None,
        w2_alpha: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float | str]]:
        """
        Automatically profiles `x` via the 3-Statistic Meta-Controller and
        dispatches to the optimal RAQ 2.0 solver.
        """
        b = self.config.bits if bits is None else bits
        qjl = self.config.unbiased_qjl if unbiased_qjl is None else unbiased_qjl
        rts = self.config.bidirectional_rts if bidirectional_rts is None else bidirectional_rts
        alpha = self.config.w2_alpha if w2_alpha is None else w2_alpha

        prof: ModalityProfile = analyze_tensor(x)
        topo = self.config.force_topology or prof.topology
        basis = self.config.force_basis or prof.basis_mode

        if topo == "sphere":
            x_hat, info = solve_raq2_sphere(x, bits=b, dist=prof.dist)
        elif topo == "3d_video":
            x_hat, info = solve_raq2_3d_video(x, bits=b, basis_mode=basis, dist=prof.dist)
        elif topo == "2d_membrane":
            x_hat, info = solve_raq2_2d(x, bits=b, basis_mode=basis, dist=prof.dist)
        elif topo == "unordered_isotropic":
            # Minimax-optimal fallback: zero prediction, pure WHT/PCA + Water-Filling
            x_hat, info = solve_raq2_1d(
                x,
                bits=b,
                order=1,
                basis_mode=basis,
                dist=prof.dist,
                bidirectional_rts=False,
                unbiased_qjl=qjl,
                w2_alpha=alpha,
                use_kalman_gain=False,
                seed=self.config.seed,
            )
        else:
            order = 2 if topo == "1d_harmonic" else 1
            # Non-stationary regime-shift guard (Chapter 17):
            # If T >= 256 and predictability jumps sharply between chunks, adapt per 128-step window!
            if x.ndim == 2 and x.shape[0] >= 256 and self.config.force_topology is None:
                T_len = x.shape[0]
                p_first = analyze_tensor(x[: T_len // 2]).predictability[0]
                p_second = analyze_tensor(x[T_len // 2 :]).predictability[0]
                if abs(p_first - p_second) > 0.25:
                    chunks = []
                    chunk_sz = 128
                    for s in range(0, T_len, chunk_sz):
                        c_hat, _ = self.quantize(
                            x[s : s + chunk_sz],
                            bits=b,
                            unbiased_qjl=qjl,
                            bidirectional_rts=rts,
                            w2_alpha=alpha,
                        )
                        chunks.append(c_hat)
                    x_hat = torch.cat(chunks, dim=0)
                    return x_hat, {
                        "actual_bits": float(b),
                        "entropy_bits": float(b),
                        "detected_topology": "nonstationary_chunked",
                        "detected_basis": "adaptive_per_chunk",
                        "detected_dist": prof.dist,
                        "anisotropy": round(prof.anisotropy, 3),
                    }

            x_hat, info = solve_raq2_1d(
                x,
                bits=b,
                order=order,
                basis_mode=basis,
                dist=prof.dist,
                bidirectional_rts=rts,
                unbiased_qjl=qjl,
                w2_alpha=alpha,
                use_kalman_gain=True,
                seed=self.config.seed,
            )

        out_info: Dict[str, float | str] = dict(info)
        out_info["detected_topology"] = topo
        out_info["detected_basis"] = basis
        out_info["detected_dist"] = prof.dist
        out_info["anisotropy"] = round(prof.anisotropy, 3)
        return x_hat, out_info

    def quantize_kv_heads(
        self,
        x: torch.Tensor,
        bits: Optional[float] = None,
        unbiased_qjl: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Fast vectorized multi-head KV-cache quantizer for x: (H, T, D)."""
        b = self.config.bits if bits is None else bits
        qjl = self.config.unbiased_qjl if unbiased_qjl is None else unbiased_qjl
        return solve_raq2_kv_batched(x, bits=b, unbiased_qjl=qjl, seed=self.config.seed)

    def encode_progressive_web(
        self,
        x: torch.Tensor,
        max_slices: int = 8,
        bits_per_slice: int = 4,
        s_min: float = 0.08,
        adaptive_waterfill: bool = True,
    ) -> RadonWebPacket:
        """
        Encodes `x` `(T, D)` or `(B, T, D)` into progressive rotated Radon hyperplane slices
        with automatic `s_min > 0` zero-slice waterfilling on predictable Elastic Web nodes.
        """
        web = ProgressiveRadonWeb(
            max_slices=max_slices,
            bits_per_slice=bits_per_slice,
            s_min=s_min,
            seed=self.config.seed,
        )
        return web.encode(x, adaptive_waterfill=adaptive_waterfill)

    def decode_progressive_web(
        self,
        pkt: RadonWebPacket,
        active_slices: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Decodes a `RadonWebPacket` truncated to ANY prefix `active_slices in 1..max_slices`."""
        web = ProgressiveRadonWeb(
            max_slices=pkt.max_slices,
            bits_per_slice=pkt.bits_per_slice,
            seed=pkt.seed,
        )
        return web.decode(pkt, active_slices=active_slices, squeeze_single_batch=(pkt.shape[0] == 1))


def quantize_auto(x: torch.Tensor, bits: float = 2.0, **kwargs) -> Tuple[torch.Tensor, Dict[str, float | str]]:
    """Convenience one-liner for universal RAQ 2.0 quantization."""
    return RAQ2().quantize(x, bits=bits, **kwargs)
