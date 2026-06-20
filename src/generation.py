"""
Tensor ring data generation.

All generation functions accept a JAX PRNG key and return JAX arrays.
"""

import jax
import jax.numpy as jnp

from .utils import reconstruct_tensor


def generate_cores(key, dim, r, signal_sd=10.0):
    """
    Generate random TR cores Q_k of shape (d_k, r_k, r_{k+1 mod n}).

    Parameters
    ----------
    key       : JAX PRNG key
    dim       : sequence of ints, mode dimensions [d_0, ..., d_{n-1}]
    r         : sequence of ints, TR ranks [r_0, ..., r_{n-1}] (circular: r_n = r_0)
    signal_sd : float, standard deviation of Gaussian entries

    Returns
    -------
    list of jnp arrays, one core per mode
    """
    n = len(dim)
    cores = []
    for k in range(n):
        key, subkey = jax.random.split(key)
        shape = (dim[k], r[k], r[(k + 1) % n])
        cores.append(signal_sd * jax.random.normal(subkey, shape))
    return cores


def generate_tensor_ring(key, dim, r, signal_sd=10.0):
    """
    Generate a clean tensor from random TR cores and reconstruct it.

    Returns the dense tensor T of shape `dim`.
    """
    cores = generate_cores(key, dim, r, signal_sd=signal_sd)
    return reconstruct_tensor(cores)


def generate_tr_data(key, dim, r, noise_sd=0.01, signal_sd=10.0):
    """
    Generate a clean tensor and a noisy version.

    Parameters
    ----------
    key      : JAX PRNG key
    dim      : sequence of ints
    r        : sequence of ints (TR ranks)
    noise_sd : float, standard deviation of additive Gaussian noise
    signal_sd: float, standard deviation of core entries

    Returns
    -------
    dict with keys "clean" and "noisy", both jnp arrays of shape `dim`
    """
    key, subkey_gen, subkey_noise = jax.random.split(key, 3)
    clean = generate_tensor_ring(subkey_gen, dim, r, signal_sd=signal_sd)
    noise = noise_sd * jax.random.normal(subkey_noise, shape=clean.shape,
                                         dtype=clean.dtype)
    return {"clean": clean, "noisy": clean + noise}
