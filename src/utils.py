"""
Core array utilities for tensor ring operations.

All functions use C-order (row-major) conventions throughout. The
khatri_rao_chain + unfold_tensor pair is mutually consistent without any
Fortran-order reshapes.
"""

import string
from functools import partial

import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Basic reshape helpers
# ---------------------------------------------------------------------------

@jax.jit
def mat_by_row(A):
    """
    Flatten each (r1, r2) matrix slice of A (d, r1, r2) into a row.
    Returns shape (d, r1*r2) in C order.
    """
    return A.reshape(A.shape[0], -1)


@partial(jax.jit, static_argnums=(1, 2))
def tensor_from_col(M, nrow, ncol):
    """
    Reconstruct a 3D tensor of shape (d, nrow, ncol) from matrix M of shape (d, nrow*ncol).
    Consistent with mat_by_row: tensor_from_col(mat_by_row(A)^T, r1, r2) recovers A^T slices.
    """
    d = M.shape[0]
    A = M.T.reshape(ncol, nrow, d)
    return A.transpose(2, 1, 0)


@partial(jax.jit, static_argnums=(1,))
def unfold_tensor(T, k):
    """
    Mode-k unfolding of tensor T (0-indexed k).
    Returns matrix of shape (T.shape[k], prod_{i != k} T.shape[i]).

    Uses C-order reshape — consistent with khatri_rao_chain ordering.
    """
    n = T.ndim
    dk = T.shape[k]
    if k == 0:
        perm = list(range(n))
    elif k == n - 1:
        perm = [n - 1] + list(range(n - 1))
    else:
        perm = [k] + list(range(k + 1, n)) + list(range(k))

    T_perm = jnp.transpose(T, perm)
    return T_perm.reshape(dk, -1)


# ---------------------------------------------------------------------------
# Tensor ring environment contraction
# ---------------------------------------------------------------------------

def khatri_rao_chain(cores):
    """
    Compute the chain matrix product over all index combinations.

    Given cores [A_0, A_1, ..., A_{m-1}] each of shape (d_k, r, r),
    returns an array of shape (d_0 * d_1 * ... * d_{m-1}, r, r) where
        result[i_0, i_1, ..., i_{m-1}] = A_0[i_0] @ A_1[i_1] @ ... @ A_{m-1}[i_{m-1}]

    The multi-index is C-ordered: the last core's index varies fastest.
    This is consistent with unfold_tensor's C-order column ordering.
    """
    if not cores:
        raise ValueError("cores must be non-empty.")
    result = cores[0]  # (d_0, r, r)
    for core in cores[1:]:
        # result: (prod_so_far, r, r),  core: (d_k, r, r)
        new = jnp.einsum("iab,jbc->ijac", result, core)
        r_size = core.shape[1]
        result = new.reshape(-1, r_size, r_size)
    return result


def compute_Qneqk(Qlist, k):
    """
    Compute the environment tensor for mode k (0-indexed).

    Returns array of shape (prod_{j != k} d_j, r, r) where each slice is
        Q_{k+1}[i_{k+1}] @ ... @ Q_{n-1}[i_{n-1}] @ Q_0[i_0] @ ... @ Q_{k-1}[i_{k-1}]

    The multi-index ordering (C-order) matches the columns of unfold_tensor(T, k).
    """
    chain_cores = list(Qlist[k + 1:]) + list(Qlist[:k])
    return khatri_rao_chain(chain_cores)


# ---------------------------------------------------------------------------
# Pi permutation
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnums=(1, 2))
def Pi(X, r1, r2):
    """
    Block-interleave permutation of a (r1*r2) x (r1*r2) matrix.

    Defines the mapping:
        X_new[i2*r1 + i1, j2*r1 + j1] = X[i1*r2 + i2, j1*r2 + j2]

    Vectorized via advanced indexing: X_new = X[inv_perm[:, None], inv_perm[None, :]]
    where inv_perm[p] = (p % r1) * r2 + (p // r1).
    """
    n = r1 * r2
    idx = jnp.arange(n)
    inv_perm = (idx % r1) * r2 + (idx // r1)
    return X[inv_perm[:, None], inv_perm[None, :]]


# ---------------------------------------------------------------------------
# Circular dimension permutation
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnums=(1,))
def circular_permute(T, k):
    """Circularly permute the dimensions of tensor T by k steps."""
    dims = T.ndim
    k_mod = k % dims
    if k_mod == 0:
        return T
    perm = list(range(k_mod, dims)) + list(range(k_mod))
    return jnp.transpose(T, perm)


# ---------------------------------------------------------------------------
# Tensor reconstruction from TR cores (used in generation and Frobenius)
# ---------------------------------------------------------------------------

def reconstruct_tensor(cores):
    """
    Reconstruct a tensor from TR cores via einsum trace contraction.

    For cores Q_0, ..., Q_{n-1} with Q_k of shape (d_k, r_k, r_{k+1}):
        T[i_0, ..., i_{n-1}] = Tr(Q_0[i_0] @ Q_1[i_1] @ ... @ Q_{n-1}[i_{n-1}])

    Builds the einsum string dynamically, e.g. for n=4:
        'iAB,jBC,kCD,lDA->ijkl'
    """
    n = len(cores)
    mode_chars = string.ascii_lowercase[:n]       # i, j, k, ...
    rank_chars = string.ascii_uppercase[:n]       # A, B, C, ...
    terms = [
        f"{mode_chars[k]}{rank_chars[k]}{rank_chars[(k + 1) % n]}"
        for k in range(n)
    ]
    einsum_str = ",".join(terms) + "->" + mode_chars
    return jnp.einsum(einsum_str, *cores)
