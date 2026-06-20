import jax
jax.config.update("jax_enable_x64", True)

from .generation import generate_cores, generate_tensor_ring, generate_tr_data
from .init import one_step_TR_decomposition, random_cores
from .als import als, als_fixed, als_with_errors
from .frobenius import frobenius_error, frobenius_error_sampled
from .sparse import build_delta_mask, als_masked_with_errors
from .utils import (
    mat_by_row,
    tensor_from_col,
    unfold_tensor,
    khatri_rao_chain,
    compute_Qneqk,
    Pi,
    circular_permute,
    reconstruct_tensor,
)

__all__ = [
    "generate_cores", "generate_tensor_ring", "generate_tr_data",
    "one_step_TR_decomposition", "random_cores",
    "als", "als_fixed", "als_with_errors",
    "frobenius_error", "frobenius_error_sampled",
    "build_delta_mask", "als_masked_with_errors",
    "mat_by_row", "tensor_from_col", "unfold_tensor",
    "khatri_rao_chain", "compute_Qneqk",
    "Pi", "circular_permute", "reconstruct_tensor",
]
