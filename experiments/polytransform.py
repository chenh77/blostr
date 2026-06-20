"""
Learning polynomial transformations via moments (Section 7.2).

Model (cyclic quadratic transformation):
    z_k^{(alpha_k)} = x_k^* Q_k^{(alpha_k)} x_{k+1},   x_k ~ CN(0, I_r)
    T_hat(alpha_1,...,alpha_d) = (1/N) sum_j prod_k z_k^{(alpha_k, j)}

Because the x_k are i.i.d. complex Gaussian, E[prod_k z_k] = tr{Q_1...Q_d}, so
the population moment tensor is exactly the TR of the true cores.

Experiment: sweep sample size N, d in {3,4}, r in {2,3}. For each setting,
generate cores -> T_true -> N samples -> T_hat -> BLOSTR + ALS -> error.

This script runs a single trial per setting by default (the paper averages
over 100 trials with IQR shading; pass --n_trials to do the same here).

Usage:
    python polytransform.py
    python polytransform.py --n_trials 20
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import generate_cores, reconstruct_tensor, one_step_TR_decomposition, als, frobenius_error


# ---------------------------------------------------------------------------
# Core sampling functions
# ---------------------------------------------------------------------------

def estimate_moment_tensor(key, Q_list, N):
    """
    Generate N i.i.d. samples from the polytransform model and return T_hat.
    """
    d = len(Q_list)
    r = Q_list[0].shape[1]

    key, sk_re, sk_im = jax.random.split(key, 3)
    X_re = jax.random.normal(sk_re, (N, d, r))
    X_im = jax.random.normal(sk_im, (N, d, r))
    X = (X_re + 1j * X_im) / jnp.sqrt(2.0)  # CN(0, I_r)

    Q_tuple = tuple(Q_list)

    def single_sample(x):
        z_vecs = []
        for k in range(d):
            xk = x[k]
            xk1 = x[(k + 1) % d]
            z_k = jnp.einsum('r,nrs,s->n', xk.conj(), Q_tuple[k], xk1)
            z_vecs.append(z_k)
        result = z_vecs[0]
        for k in range(1, d):
            result = jnp.tensordot(result, z_vecs[k], axes=0)
        return result

    samples = jax.vmap(single_sample)(X)
    T_hat = jnp.mean(samples, axis=0)
    return T_hat.real  # population tensor is real (TR of real cores)


# ---------------------------------------------------------------------------
# Single-trial function
# ---------------------------------------------------------------------------

def run_trial(key, dim, r, N, als_max_iter=10, als_lamb=1e-6):
    key, sk_gen = jax.random.split(key)
    Q_true = generate_cores(sk_gen, dim, [r] * len(dim), signal_sd=1.0)
    T_true = reconstruct_tensor(Q_true)

    key, sk_samp = jax.random.split(key)
    T_hat = estimate_moment_tensor(sk_samp, Q_true, N)

    T_true_jnp = jnp.array(T_true.real)
    err_T_hat = float(jnp.linalg.norm(T_true_jnp - T_hat) / (jnp.linalg.norm(T_true_jnp) + 1e-30))

    try:
        Q_init = one_step_TR_decomposition(np.array(T_hat), r1=r, r2=r, seed=0)
        err_blostr = float(frobenius_error(T_true_jnp, Q_init, relative=True))
    except Exception as e:
        print(f"  BLOSTR failed: {e}")
        err_blostr, Q_init = float("nan"), None

    if Q_init is not None:
        als_res = als(T_hat, Q_init, max_iter=als_max_iter, lamb=als_lamb, epsilon=1e-10)
        err_als = float(frobenius_error(T_true_jnp, als_res["Qlist"], relative=True))
    else:
        err_als = float("nan")

    return {"error_T_hat": err_T_hat, "error_blostr": err_blostr, "error_als": err_als}


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment(d_values=(3, 4), r_values=(2, 3),
                    n_values=(100, 300, 1000, 3000, 10000, 30000),
                    n_val=12, n_trials=1, als_max_iter=10, als_lamb=1e-6, seed=42):
    records = []
    master_key = jax.random.PRNGKey(seed)

    for d in d_values:
        for r in r_values:
            dim = [n_val] * d
            print(f"\n=== d={d}, r={r}, dim={dim} ===")
            for N in n_values:
                t0 = time.time()
                errs = {"error_T_hat": [], "error_blostr": [], "error_als": []}
                for trial in range(n_trials):
                    master_key, trial_key = jax.random.split(master_key)
                    res = run_trial(trial_key, dim, r, N, als_max_iter=als_max_iter, als_lamb=als_lamb)
                    for k in errs:
                        errs[k].append(res[k])
                    records.append({"d": d, "r": r, "N": N, "trial": trial, **res})
                elapsed = time.time() - t0
                print(f"  N={N:6d}: T_hat={np.nanmean(errs['error_T_hat']):.3e}  "
                      f"BLOSTR={np.nanmean(errs['error_blostr']):.3e}  "
                      f"ALS={np.nanmean(errs['error_als']):.3e}  ({elapsed:.1f}s)")

    return pd.DataFrame(records)


def plot_results(df, out_path):
    d_vals = sorted(df["d"].unique())
    r_vals = sorted(df["r"].unique())
    settings = [(d, r) for d in d_vals for r in r_vals]

    fig, axes = plt.subplots(1, len(settings), figsize=(3.8 * len(settings), 3.8), constrained_layout=False)
    if len(settings) == 1:
        axes = [axes]

    colors = {"error_T_hat": "#2196F3", "error_als": "#4CAF50"}
    legend_labels = {"error_T_hat": "Estimation error", "error_als": "BLOSTR + ALS"}

    for idx, (d, r) in enumerate(settings):
        ax = axes[idx]
        sub = df[(df["d"] == d) & (df["r"] == r)]
        N_vals = sorted(sub["N"].unique())

        for col in ["error_T_hat", "error_als"]:
            medians, q25s, q75s = [], [], []
            for N in N_vals:
                vals = sub[sub["N"] == N][col].dropna().values
                medians.append(np.median(vals))
                q25s.append(np.percentile(vals, 25))
                q75s.append(np.percentile(vals, 75))
            ax.plot(N_vals, medians, "o-", color=colors[col], label=legend_labels[col],
                     linewidth=1.4, markersize=4)
            ax.fill_between(N_vals, q25s, q75s, color=colors[col], alpha=0.15)

        N_arr = np.array(N_vals, dtype=float)
        blue_medians = [np.median(sub[sub["N"] == N]["error_T_hat"].dropna().values) for N in N_vals]
        ref = blue_medians[0] * np.sqrt(N_vals[0]) / np.sqrt(N_arr)
        ax.plot(N_arr, ref, "k--", linewidth=1.2, alpha=0.6, label=r"$N^{-1/2}$")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Sample size $N$")
        if idx == 0:
            ax.set_ylabel("Relative Frobenius error")
        ax.set_title(f"$d={d}$, $r={r}$")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, fancybox=True)
    plt.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.01)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base, "results")
    figures_dir = os.path.join(base, "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    df = run_experiment(n_trials=args.n_trials, seed=args.seed)
    df.to_csv(os.path.join(results_dir, "polytransform.csv"), index=False)
    plot_results(df, os.path.join(figures_dir, "polytransform.pdf"))
