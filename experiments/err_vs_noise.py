"""
Relative reconstruction error vs noise scale (Section 6).

Same BLOSTR-vs-random, full-vs-Delta comparison as err_vs_iteration.py, but
with a fixed ALS budget (3 sweeps) and noise scale swept on the x-axis.

This script runs a single seed per setting (the paper averages over 100
trials with std-dev bands; pass --n_trials to do the same here).

Usage:
    python err_vs_noise.py
    python err_vs_noise.py --n_trials 20
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import jax

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import (
    generate_tr_data, random_cores, one_step_TR_decomposition,
    als_with_errors, build_delta_mask, als_masked_with_errors,
)

RANKS = (2, 3, 4, 5)
DIM_SETS = {3: 30, 4: 30}
ITERS_TO_EVAL = 3
SIGNAL_SD = 10.0
LAMB = 1e-6
NOISE_SCALES = np.logspace(-5, 0, num=10)  # 1e-5 ... 1.0, matches the paper's tick labels


def run_trial(key, dims, r, noise_scale, seed):
    data = generate_tr_data(key, dims, [r] * len(dims), noise_sd=noise_scale, signal_sd=SIGNAL_SD)
    Tc, Tn = data["clean"], data["noisy"]

    Q_rand = random_cores(key, dims, [r] * len(dims), signal_sd=SIGNAL_SD)
    Q_blostr = one_step_TR_decomposition(np.array(Tn), r1=r, r2=r, seed=seed)
    Delta = build_delta_mask(dims, seed=seed)

    res_rand_full = als_with_errors(Tc, Tn, Q_rand, max_iter=ITERS_TO_EVAL, lamb=LAMB)
    res_blostr_full = als_with_errors(Tc, Tn, Q_blostr, max_iter=ITERS_TO_EVAL, lamb=LAMB)
    res_rand_delta = als_masked_with_errors(Tc, Tn, Q_rand, Delta, max_iter=ITERS_TO_EVAL, lamb=LAMB)
    res_blostr_delta = als_masked_with_errors(Tc, Tn, Q_blostr, Delta, max_iter=ITERS_TO_EVAL, lamb=LAMB)

    return {
        ("full", "rand"): res_rand_full["errors_clean"][-1],
        ("full", "init"): res_blostr_full["errors_clean"][-1],
        ("delta", "rand"): res_rand_delta["errors_clean"][-1],
        ("delta", "init"): res_blostr_delta["errors_clean"][-1],
    }


def run_experiment(n_trials=1, seed=0):
    rows = []
    for d, n in DIM_SETS.items():
        dims = [n] * d
        for r in RANKS:
            for noise_scale in NOISE_SCALES:
                for trial in range(n_trials):
                    key = jax.random.PRNGKey(seed + 1000 * trial)
                    finals = run_trial(key, dims, r, float(noise_scale), seed=seed + trial)
                    for (access, method), err in finals.items():
                        rows.append({
                            "d": d, "rank": r, "noise_scale": float(noise_scale), "trial": trial,
                            "access": access, "method": method, "error": err,
                        })
            print(f"d={d}, r={r}: done ({n_trials} trial(s) x {len(NOISE_SCALES)} noise scales)")
    return pd.DataFrame(rows)


STYLE = {
    ("delta", "init"): dict(color="red", linestyle="-", marker="^", label=r"BLOSTR $\Delta$"),
    ("delta", "rand"): dict(color="blue", linestyle="-", marker="^", label=r"Random $\Delta$"),
    ("full", "init"): dict(color="red", linestyle="--", marker="o", label="BLOSTR full"),
    ("full", "rand"): dict(color="blue", linestyle="--", marker="o", label="Random full"),
}


def plot_results(df, out_path):
    fig, axes = plt.subplots(len(DIM_SETS), len(RANKS), figsize=(13, 6), constrained_layout=True)
    for row, d in enumerate(DIM_SETS):
        for col, r in enumerate(RANKS):
            ax = axes[row, col]
            sub = df[(df["d"] == d) & (df["rank"] == r)]
            for (access, method), style in STYLE.items():
                curve = sub[(sub["access"] == access) & (sub["method"] == method)]
                med = curve.groupby("noise_scale")["error"].median()
                ax.plot(med.index, med.values, linewidth=1.6, markersize=4, **style)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"d={d}, r={r}")
            if row == len(DIM_SETS) - 1:
                ax.set_xlabel("Noise Scale")
            if col == 0:
                ax.set_ylabel("Relative Error")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base, "results")
    figures_dir = os.path.join(base, "figures")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    df = run_experiment(n_trials=args.n_trials, seed=args.seed)
    df.to_csv(os.path.join(results_dir, "err_vs_noise.csv"), index=False)
    plot_results(df, os.path.join(figures_dir, "err_vs_noise.pdf"))
