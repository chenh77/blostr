"""
Alternating Least Squares (ALS) for tensor ring decomposition.

  - `als_step` (one full sweep) is JIT-compiled for speed.
  - `als` provides a Python loop with early stopping for interactive use.
  - `als_fixed` wraps jax.lax.fori_loop for a fully JIT-able fixed-iteration version.

Update rule for core k (ridge regularized):
    X   = mat_by_row(Qneqk).T          shape (r^2, prod_{j≠k} d_j)
    Q_k = T_(k) @ X.T @ inv(X @ X.T + λI)
where T_(k) is the mode-k unfolding and Qneqk is the environment chain.
"""

from functools import partial

import jax
import jax.numpy as jnp

from .utils import mat_by_row, tensor_from_col, unfold_tensor, compute_Qneqk


# ---------------------------------------------------------------------------
# Single-core update (JIT per mode k)
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnums=(2,))
def _update_core(T, Qlist_tuple, k, lamb):
    """
    Compute the ALS update for core k and return the updated Qlist tuple.

    Parameters
    ----------
    T           : jnp array, target tensor
    Qlist_tuple : tuple of jnp arrays (TR cores)
    k           : int (static), mode index to update (0-based)
    lamb        : float, ridge regularization coefficient

    Returns
    -------
    Updated tuple of TR cores with core k replaced.
    """
    Qlist = list(Qlist_tuple)
    Qneqk = compute_Qneqk(Qlist, k)      # (prod_{j≠k} d_j, r, r)
    T_mat = unfold_tensor(T, k)           # (d_k, prod_{j≠k} d_j)
    X = mat_by_row(Qneqk).T              # (r^2, prod_{j≠k} d_j)
    A = X @ X.T + lamb * jnp.eye(X.shape[0], dtype=X.dtype)
    Q_mat = T_mat @ X.T @ jnp.linalg.inv(A)  # (d_k, r^2)
    r1, r2 = Qlist[k].shape[1], Qlist[k].shape[2]
    new_Qk = tensor_from_col(Q_mat, r1, r2)
    return tuple(Qlist[:k] + [new_Qk] + Qlist[k + 1:])


# ---------------------------------------------------------------------------
# Full sweep (one pass over all modes)
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnums=(2,))
def als_step(T, Qlist_tuple, n, lamb):
    """
    One full ALS sweep over all n modes.

    Parameters
    ----------
    T           : jnp array
    Qlist_tuple : tuple of jnp arrays
    n           : int (static), number of modes
    lamb        : float, ridge coefficient

    Returns
    -------
    Updated Qlist tuple after one sweep.
    """
    for k in range(n):
        Qlist_tuple = _update_core(T, Qlist_tuple, k, lamb)
    return Qlist_tuple


# ---------------------------------------------------------------------------
# Python-loop ALS with early stopping
# ---------------------------------------------------------------------------

def als(T, Qlist, max_iter=1000, epsilon=1e-12, lamb=1e-6, verbose=False):
    """
    ALS with convergence check on relative core change.

    Parameters
    ----------
    T        : jnp array, target tensor
    Qlist    : list of jnp arrays, initial TR cores
    max_iter : int, maximum sweeps
    epsilon  : float, stopping threshold on relative Frobenius change of cores
    lamb     : float, ridge regularization
    verbose  : bool, print per-iteration diagnostics

    Returns
    -------
    dict with keys:
        "Qlist"      : list of updated cores
        "iter"       : number of completed sweeps
        "final_diff" : final relative change
    """
    n = len(Qlist)
    Qlist_t = tuple(Qlist)
    diff = float("inf")
    it = 0

    while diff > epsilon and it < max_iter:
        Qlist_old = Qlist_t
        Qlist_t = als_step(T, Qlist_t, n, lamb)

        diff = float(sum(
            jnp.linalg.norm(Qlist_t[k] - Qlist_old[k]) /
            (jnp.linalg.norm(Qlist_old[k]) + 1e-30)
            for k in range(n)
        ))
        it += 1
        if verbose:
            print(f"Iter {it:4d}: rel_diff = {diff:.3e}")

    return {"Qlist": list(Qlist_t), "iter": it, "final_diff": diff}


# ---------------------------------------------------------------------------
# Fully JIT-able fixed-iteration ALS (no early stopping)
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnums=(2, 3))
def als_fixed(T, Qlist_tuple, n, max_iter, lamb):
    """
    Fixed-iteration ALS, fully JIT-compiled via jax.lax.fori_loop.

    Parameters
    ----------
    T           : jnp array
    Qlist_tuple : tuple of jnp arrays
    n           : int (static)
    max_iter    : int (static)
    lamb        : float

    Returns
    -------
    Updated Qlist tuple after max_iter sweeps.
    """
    def body(_, Qlist_t):
        for k in range(n):
            Qlist_t = _update_core(T, Qlist_t, k, lamb)
        return Qlist_t

    return jax.lax.fori_loop(0, max_iter, body, Qlist_tuple)


# ---------------------------------------------------------------------------
# Error-tracking variant (for learning curve experiments)
# ---------------------------------------------------------------------------

def als_with_errors(T_clean, T_noisy, Qlist, max_iter=1000, lamb=1e-6,
                    record_initial=True):
    """
    ALS on T_noisy while recording per-iteration Frobenius errors against
    both T_clean and T_noisy.

    Errors are relative: ||T - T_hat||_F / ||T||_F.

    Returns
    -------
    dict with keys "errors_clean", "errors_noisy", "Qlist", "iter"
    """
    from .frobenius import frobenius_error

    n = len(Qlist)
    Qlist_t = tuple(Qlist)
    errors_clean, errors_noisy = [], []

    if record_initial:
        errors_clean.append(float(frobenius_error(T_clean, list(Qlist_t), relative=True)))
        errors_noisy.append(float(frobenius_error(T_noisy, list(Qlist_t), relative=True)))

    for it in range(max_iter):
        Qlist_t = als_step(T_noisy, Qlist_t, n, lamb)
        errors_clean.append(float(frobenius_error(T_clean, list(Qlist_t), relative=True)))
        errors_noisy.append(float(frobenius_error(T_noisy, list(Qlist_t), relative=True)))

    return {
        "errors_clean": errors_clean,
        "errors_noisy": errors_noisy,
        "Qlist": list(Qlist_t),
        "iter": max_iter,
    }
