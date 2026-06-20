"""
Warm-start initialization for tensor ring decomposition.

Algorithm (one_step_TR_decomposition):
  1. Pick 4 random middle-index slices of T.
  2. Compute SVD-based eigendecomposition on pairs of slices.
  3. Cluster eigenvalues via size-constrained k-means into r2 groups of r1.
  4. Build the block structure and recover Q_1, Q_n, then Q_2, ..., Q_{n-1}.
"""

from itertools import chain, product

import numpy as np
from scipy.linalg import block_diag
from k_means_constrained import KMeansConstrained
import jax.numpy as jnp

from .utils import Pi as Pi_jax


# ---------------------------------------------------------------------------
# Helpers (numpy-based; called once at init time)
# ---------------------------------------------------------------------------

def _slice_middle(T, mid_idx):
    """Fix all middle indices of T, returning a (d_0, d_{n-1}) matrix."""
    slicer = (slice(None),) + tuple(mid_idx) + (slice(None),)
    return T[slicer]


def _random_middle_indices(dims, seed):
    """
    Choose 4 distinct multi-indices for the middle modes of T.

    dims : full shape tuple of T
    Returns dict with keys i1, i2, i1_prime, i2_prime.
    """
    rng = np.random.default_rng(seed)
    middle_dims = dims[1:-1]
    all_idx = list(product(*[range(d) for d in middle_dims]))
    if len(all_idx) < 4:
        raise ValueError("Need at least 4 middle-index combinations.")
    chosen = rng.choice(len(all_idx), size=4, replace=False)
    i1, i2, i1p, i2p = [all_idx[c] for c in chosen]
    return {"i1": i1, "i2": i2, "i1_prime": i1p, "i2_prime": i2p}


def _svd_eigen(T1, T2, r1, r2):
    """
    Estimate eigenvalues / eigenvectors of T1 @ pinv(T2) via truncated SVD.

    Uses rank-(r1*r2) truncation for numerical stability.
    Returns dict {"values": eigenvalues, "vectors": eigenvectors}.
    """
    prodr = r1 * r2
    U1, s1, Vh1 = np.linalg.svd(T1, full_matrices=False)
    U2, s2, Vh2 = np.linalg.svd(T2, full_matrices=False)

    A = U1[:, :prodr] @ np.diag(s1[:prodr]) @ Vh1[:prodr, :]
    B = U2[:, :prodr] @ np.diag(1.0 / s2[:prodr]) @ Vh2[:prodr, :]
    eigenvals, eigenvecs = np.linalg.eig(A @ B.T)
    return {"values": eigenvals, "vectors": eigenvecs}


def _cluster_eigenvalues(eigvals, r1, r2, seed, max_attempts=10, label=""):
    """
    Group r1*r2 dominant eigenvalues into r2 clusters of size r1 each
    using size-constrained k-means.

    Returns a list of r2 lists, each containing r1 *1-based* indices into eigvals.
    """
    r1, r2 = int(r1), int(r2)
    eigvals = np.asarray(eigvals)
    top_idx = np.argsort(np.abs(eigvals))[::-1][: r1 * r2]
    data = np.column_stack((eigvals[top_idx].real, eigvals[top_idx].imag))

    for attempt in range(max_attempts):
        try:
            model = KMeansConstrained(
                n_clusters=r2, size_min=r1, size_max=r1,
                random_state=int(seed) + attempt,
            )
            model.fit(data)
            clusters = []
            for i in range(r2):
                members = np.where(model.labels_ == i)[0]
                if len(members) != r1:
                    raise ValueError(f"{label} cluster {i} size {len(members)} != {r1}")
                clusters.append((top_idx[members] + 1).tolist())  # 1-based
            return clusters
        except Exception:
            if attempt == max_attempts - 1:
                raise


def _Pi_numpy(X, r1, r2):
    """Numpy version of the Pi permutation (used during init only)."""
    n = r1 * r2
    idx = np.arange(n)
    inv_perm = (idx % r1) * r2 + (idx // r1)
    return X[np.ix_(inv_perm, inv_perm)]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def one_step_TR_decomposition(T, r1, r2, seed=42):
    """
    Warm-start initialization of TR cores using SVD-based eigendecomposition
    and size-constrained k-means clustering.

    Parameters
    ----------
    T    : numpy or jnp array, shape (d_0, d_1, ..., d_{n-1})
    r1   : int, first TR rank factor  (actual rank = r1 * r2)
    r2   : int, second TR rank factor
    seed : int, random seed

    Returns
    -------
    list of n jnp arrays, Q_k of shape (d_k, r1*r2 or r2, r2)
    """
    T = np.asarray(T)
    r1, r2, seed = int(r1), int(r2), int(seed)
    d = T.shape
    n = len(d)

    # Step 1: pick random middle-index slices
    idx = _random_middle_indices(d, seed)
    Ti1  = _slice_middle(T, idx["i1"])
    Ti2  = _slice_middle(T, idx["i2"])
    Ti1p = _slice_middle(T, idx["i1_prime"])
    Ti2p = _slice_middle(T, idx["i2_prime"])

    # Step 2: SVD-based eigendecomposition
    eig1 = _svd_eigen(Ti1, Ti2, r1, r2)
    eig2 = _svd_eigen(Ti1p, Ti2p, r1, r2)

    # Step 3: size-constrained k-means clustering
    grouped1 = _cluster_eigenvalues(eig1["values"], r1, r2, seed=seed, label="eig1")
    grouped2 = _cluster_eigenvalues(eig2["values"], r1, r2, seed=seed, label="eig2")

    # Row-wise flatten of cluster groups → permutation indices (0-based)
    perm1 = np.array(list(chain.from_iterable(np.array(grouped1).T))) - 1
    perm2 = np.array(list(chain.from_iterable(np.array(grouped2).T))) - 1

    # Step 4: build D, D', E and extract block structure
    D  = eig1["vectors"][:, perm1]
    Dp = eig2["vectors"][:, perm2]
    E  = np.linalg.pinv(D) @ Dp

    def F_fun(i, j):
        # 1-based i, j  →  0-based block rows/cols in E
        idx1 = [k * r2 + (i - 1) for k in range(r1)]
        idx2 = [k * r2 + (j - 1) for k in range(r1)]
        return E[np.ix_(idx1, idx2)]

    K_list = [np.eye(r1)]
    for t in range(2, r2 + 1):
        K_list.append(F_fun(1, 1) @ np.linalg.inv(F_fun(t, 1)))
    K = block_diag(*K_list)

    Q1_1 = D @ np.linalg.inv(_Pi_numpy(K, r2, r1))

    # Step 5: recover Q_n from the all-ones middle slice
    mid_ones = (slice(None),) + tuple(0 for _ in range(n - 2)) + (slice(None),)
    T_ones = T[mid_ones]
    Qn_1 = (np.linalg.pinv(Q1_1) @ T_ones).T

    # Step 6: recover middle cores via pseudo-inverse
    index_grid = list(product(*[range(d[k]) for k in range(1, n - 1)]))
    R_hat_list = [
        (np.linalg.pinv(Q1_1) @ _slice_middle(T, idx) @ np.linalg.pinv(Qn_1.T))[:r2, :r2]
        for idx in index_grid
    ]

    # Step 7: pack into TR core tensors
    Q_list = [None] * n
    # Q_0: shape (d_0, r1, r2) — stored as (d_0, r2, r1) in the reshape below
    Q_list[0] = np.transpose(
        Q1_1.T.reshape((r2, r1, d[0]), order="F"), (2, 1, 0)
    )
    # Q_{n-1}: shape (d_{n-1}, r2, r1)
    Q_list[-1] = np.transpose(
        Qn_1.T.reshape((r2, r1, d[-1]), order="F"), (2, 0, 1)
    )

    for k in range(1, n - 1):
        dk = d[k]
        Qk = np.zeros((dk, r2, r2), dtype=complex)
        for ik in range(dk):
            lookup = tuple(ik if i == k - 1 else 0 for i in range(n - 2))
            pos = index_grid.index(lookup)
            Qk[ik] = R_hat_list[pos]
        Q_list[k] = Qk

    return [jnp.array(q) for q in Q_list]


def random_cores(key, dim, r, signal_sd=10.0):
    """
    Random TR core initialization (no structure). Convenience wrapper that
    uses the generation module so callers only need to import init.
    """
    from .generation import generate_cores
    return generate_cores(key, dim, r, signal_sd=signal_sd)
