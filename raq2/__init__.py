"""RAQ 2.0 — Universal Adaptive & Laminar Path-Space Radon-Sheaf Quantization."""

from .codec import RAQ2, RAQ2Config, quantize_auto
from .codebooks import convex_water_filling, get_lloyd_max, quantize_e8
from .laminar import (
    KailathWebVelocityNet,
    LaminarRAQAutoencoder,
    ProgressiveRadonWeb,
    RadonWebPacket,
    build_rotated_stiefel_frames,
    compute_kailath_web_context,
    laminar_path_elbo_terms,
    measure_trajectory_laminarity,
    project_bounded_hyperplane_disk,
    solve_bounded_hyperplanes,
)
from .meta_controller import DiscountedHedgeSwitcher, ModalityProfile, analyze_tensor
from .solvers import (
    black_rangarajan_weight,
    solve_raq2_1d,
    solve_raq2_2d,
    solve_raq2_3d_video,
    solve_raq2_sphere,
    wyner_ziv_e8_decode_sheaf,
    wyner_ziv_e8_encode_parallel,
)
from .transforms import (
    CausalOjaBasis,
    alpha_orthogonal_qjl,
    fwht,
    orthogonal_radon_qjl_encode_decode,
)

__all__ = [
    "RAQ2",
    "RAQ2Config",
    "quantize_auto",
    "ModalityProfile",
    "analyze_tensor",
    "DiscountedHedgeSwitcher",
    "convex_water_filling",
    "get_lloyd_max",
    "quantize_e8",
    "fwht",
    "CausalOjaBasis",
    "alpha_orthogonal_qjl",
    "orthogonal_radon_qjl_encode_decode",
    "black_rangarajan_weight",
    "solve_raq2_1d",
    "solve_raq2_2d",
    "solve_raq2_3d_video",
    "solve_raq2_sphere",
    "wyner_ziv_e8_encode_parallel",
    "wyner_ziv_e8_decode_sheaf",
    "KailathWebVelocityNet",
    "LaminarRAQAutoencoder",
    "ProgressiveRadonWeb",
    "RadonWebPacket",
    "build_rotated_stiefel_frames",
    "compute_kailath_web_context",
    "laminar_path_elbo_terms",
    "measure_trajectory_laminarity",
    "project_bounded_hyperplane_disk",
    "solve_bounded_hyperplanes",
]
