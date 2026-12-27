"""Educational 16-bit SPN cipher and cryptanalysis table builders."""

from .cipher import (
    INV_P_PERM,
    INV_SBOX,
    P_PERM,
    SBOX,
    decrypt_block,
    derive_round_keys,
    encrypt_block,
)
from .metrics import (
    compute_all_metrics,
    compute_round_diffusion,
    compute_sac,
    compute_sbox_bounds,
)
from .tables import build_ddt, build_lat
from .trails import (
    find_differential_trails,
    find_linear_trails,
    find_top_ddt_entries,
    find_top_lat_entries,
    score_differential_trail,
    score_linear_trail,
)

__all__ = [
    "SBOX",
    "INV_SBOX",
    "P_PERM",
    "INV_P_PERM",
    "derive_round_keys",
    "encrypt_block",
    "decrypt_block",
    "build_ddt",
    "build_lat",
    "compute_sac",
    "compute_round_diffusion",
    "compute_sbox_bounds",
    "compute_all_metrics",
    "find_top_ddt_entries",
    "find_top_lat_entries",
    "score_differential_trail",
    "score_linear_trail",
    "find_differential_trails",
    "find_linear_trails",
]
