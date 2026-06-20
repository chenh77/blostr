"""
Frobenius error metrics for tensor ring approximation.

  - frobenius_error          : exact computation via reconstruct_tensor + einsum
  - frobenius_error_sampled  : Monte-Carlo estimate (faster for large tensors)
"""

from functools import partial

import jax
import jax.numpy as jnp

from .utils import reconstruct_tensor


@partial(jax.jit, static_argnums=(2,))
def frobenius_error(T, Q_list, relative=True):
    """
    Exact Frobenius reconstruction error.

    Reconstructs T_hat = TR(Q_list) and computes ||T - T_hat||_F.

    Parameters
    ----------
    T        : jnp array, ground-truth tensor
    Q_list   : list of jnp arrays, TR cores
    relative : bool, if True return relative error ||T - T_hat|| / ||T||

    Returns
    -------
    Scalar jnp float. If relative=True returns relative error, else absolute.
    """
    T_hat = reconstruct_tensor(Q_list)
    diff = T - T_hat
    err = jnp.linalg.norm(diff)
    if relative:
        return err / (jnp.linalg.norm(T) + 1e-30)
    return err


def frobenius_error_sampled(T, Q_list, key, num_samples=5000, relative=True):
    """
    Monte-Carlo estimate of the Frobenius reconstruction error.

    Samples `num_samples` random index tuples and extrapolates to the full tensor.
    Much faster than the exact version for large tensors.

    Parameters
    ----------
    T           : jnp array
    Q_list      : list of jnp arrays, TR cores
    key         : JAX PRNG key
    num_samples : int, number of random samples
    relative    : bool

    Returns
    -------
    Scalar estimate of the Frobenius (relative or absolute) error.
    """
    dims = T.shape
    n = len(dims)
    total = jnp.prod(jnp.array(dims, dtype=jnp.float64))
    scale = jnp.sqrt(total / num_samples)

    keys = jax.random.split(key, n)
    indices = [jax.random.randint(keys[k], (num_samples,), 0, dims[k]) for k in range(n)]
    idx_tuple = tuple(indices)

    T_vals = T[idx_tuple]

    def trace_at(flat_idx):
        """Compute Tr(Q_0[i_0] @ ... @ Q_{n-1}[i_{n-1}]) for a single index tuple."""
        result = Q_list[0][flat_idx[0]]
        for m in range(1, n):
            result = result @ Q_list[m][flat_idx[m]]
        return jnp.trace(result)

    idx_stack = jnp.stack(indices, axis=1)  # (num_samples, n)
    T_hat_vals = jax.vmap(trace_at)(idx_stack)

    diff = T_vals - T_hat_vals
    err = jnp.linalg.norm(diff) * scale

    if relative:
        T_norm = jnp.linalg.norm(T_vals) * scale
        return err / (T_norm + 1e-30)
    return err
