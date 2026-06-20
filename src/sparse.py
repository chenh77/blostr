"""
Sparse-observation ALS for tensor ring decomposition (Algorithm 3, Eq. 13/21-22).

build_delta_mask constructs the optimal-sample-complexity observation pattern
Delta from Eq. (13): four random middle-index slices plus, for every circular
shift k, the slice with all middle indices fixed to the first position. ALS is
then restricted to these observed entries via a masked, row-wise ridge
least-squares solve (Eq. 21-22), formulated as a weighted normal equation so
every row has the same shape regardless of how many entries it observes
(avoiding ragged per-row index sets).
"""

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

from .init import _random_middle_indices
from .utils import mat_by_row, tensor_from_col, unfold_tensor, compute_Qneqk
from .frobenius import frobenius_error


# ---------------------------------------------------------------------------
# Observation mask (Eq. 13)
# ---------------------------------------------------------------------------

def build_delta_mask(dims, seed=42):
    """
    Build the boolean observation mask Delta (Eq. 13) for a tensor of shape `dims`.

    Combines:
      1) the four random middle-index slices used by one_step_TR_decomposition;
      2) for every circular shift k, the slice with all middle (n-2) indices
         fixed to 0, observed in the shifted axis order.

    Returns
    -------
    numpy bool array of shape `dims`
    """
    n = len(dims)
    dims = tuple(int(d) for d in dims)
    Delta = np.zeros(dims, dtype=bool)

    idx = _random_middle_indices(dims, seed)
    for mid in (idx["i1"], idx["i2"], idx["i1_prime"], idx["i2_prime"]):
        slicer = (slice(None),) + tuple(mid) + (slice(None),)
        Delta[slicer] = True

    for k in range(n):
        perm = list(range(k, n)) + list(range(k))
        inv_perm = list(np.argsort(perm))
        Delta_perm = np.zeros(dims, dtype=bool).transpose(perm)
        slicer = (slice(None),) + (0,) * (n - 2) + (slice(None),)
        Delta_perm[slicer] = True
        Delta |= Delta_perm.transpose(inv_perm)

    return Delta


# ---------------------------------------------------------------------------
# Masked single-core update (weighted normal equations, no ragged indexing)
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnums=(2,))
def _masked_update_core(T, Qlist_tuple, k, Delta_mask, lamb):
    """
    Ridge least-squares update for core k restricted to entries where
    Delta_mask is True, formulated as a weighted normal equation so that
    every row uses the same shape regardless of how many entries are
    observed:
        G_i = sum_n M[i,n] Z[n,:] (x) Z[n,:]
        b_i = sum_n M[i,n] T[i,n] Z[n,:]
        x_i = solve(G_i + lamb I, b_i)
    Equivalent to solving the masked least-squares problem of Eq. (22)
    restricted to the observed columns of row i.
    """
    Qlist = list(Qlist_tuple)
    Qneqk = compute_Qneqk(Qlist, k)
    T_mat = unfold_tensor(T, k)
    M_mat = unfold_tensor(Delta_mask, k).astype(T.dtype)
    Z = mat_by_row(Qneqk)  # (N, r^2)

    G = jnp.einsum('in,na,nb->iab', M_mat, Z, Z)
    b = jnp.einsum('in,in,na->ia', M_mat, T_mat, Z)
    rdim = Z.shape[1]
    A = G + lamb * jnp.eye(rdim, dtype=G.dtype)[None, :, :]
    Q_mat = jnp.linalg.solve(A, b[..., None]).squeeze(-1)

    r1, r2 = Qlist[k].shape[1], Qlist[k].shape[2]
    new_Qk = tensor_from_col(Q_mat, r1, r2)
    return tuple(Qlist[:k] + [new_Qk] + Qlist[k + 1:])


@partial(jax.jit, static_argnums=(2,))
def masked_als_step(T, Qlist_tuple, n, Delta_mask, lamb):
    """One full masked ALS sweep over all n modes."""
    for k in range(n):
        Qlist_tuple = _masked_update_core(T, Qlist_tuple, k, Delta_mask, lamb)
    return Qlist_tuple


# ---------------------------------------------------------------------------
# Error-tracking masked ALS (for Figures 3-5)
# ---------------------------------------------------------------------------

def als_masked_with_errors(T_clean, T_noisy, Qlist, Delta_mask, max_iter=10,
                            lamb=1e-6, record_initial=True):
    """
    Masked ALS on T_noisy restricted to Delta_mask, recording per-iteration
    Frobenius errors against both T_clean and T_noisy (errors are always
    evaluated on the full tensors; only fitting is restricted to Delta_mask).

    Returns
    -------
    dict with keys "errors_clean", "errors_noisy", "Qlist", "iter"
    """
    n = len(Qlist)
    Qlist_t = tuple(Qlist)
    errors_clean, errors_noisy = [], []

    if record_initial:
        errors_clean.append(float(frobenius_error(T_clean, list(Qlist_t), relative=True)))
        errors_noisy.append(float(frobenius_error(T_noisy, list(Qlist_t), relative=True)))

    for it in range(max_iter):
        Qlist_t = masked_als_step(T_noisy, Qlist_t, n, Delta_mask, lamb)
        errors_clean.append(float(frobenius_error(T_clean, list(Qlist_t), relative=True)))
        errors_noisy.append(float(frobenius_error(T_noisy, list(Qlist_t), relative=True)))

    return {
        "errors_clean": errors_clean,
        "errors_noisy": errors_noisy,
        "Qlist": list(Qlist_t),
        "iter": max_iter,
    }
