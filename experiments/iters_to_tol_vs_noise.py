"""
Iterations to reach tolerance vs noise scale (Section 6).

For BLOSTR (Algorithm 3, Delta-restricted ALS) initialization, records how
many ALS sweeps (within a budget of 10) are needed for the noisy relative
reconstruction error to drop below a tolerance of 1e-5, across the same
noise-scale grid as err_vs_noise.py. Bucketed into {0, 1-3, 4-7, 8-10, fail}
and plotted as a stacked bar per noise scale, matching the paper's figure.

This script runs a single seed per setting (the paper averages the bucket
proportions over 100 trials; pass --n_trials to do the same here).

Usage:
    python iters_to_tol_vs_noise.py
    python iters_to_tol_vs_noise.py --n_trials 20
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import jax

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import generate_tr_data, one_step_TR_decomposition, build_delta_mask, als_masked_with_errors

RANKS = (2, 3, 4, 5)
DIM_SETS = {3: 30, 4: 30}
BUDGET_MAX_ITER = 10
TOL = 1e-5
SIGNAL_SD = 10.0
LAMB = 1e-6
NOISE_SCALES = np.logspace(-5, 0, num=10)

BINS = [(0, 0), (1, 3), (4, 7), (8, 10)]
BIN_LABELS = ["0", "1-3", "4-7", "8-10", "fail"]


def iters_to_tol(errors_noisy, tol):
    for it, e in enumerate(errors_noisy):
        if e <= tol:
            return it
    return None  # censored: never reached tol within the budget


def run_trial(key, dims, r, noise_scale, seed):
    data = generate_tr_data(key, dims, [r] * len(dims), noise_sd=noise_scale, signal_sd=SIGNAL_SD)
    Tc, Tn = data["clean"], data["noisy"]

    Q_blostr = one_step_TR_decomposition(np.array(Tn), r1=r, r2=r, seed=seed)
    Delta = build_delta_mask(dims, seed=seed)
    res = als_masked_with_errors(Tc, Tn, Q_blostr, Delta, max_iter=BUDGET_MAX_ITER, lamb=LAMB)
    return iters_to_tol(res["errors_noisy"], TOL)


def _bucket(it):
    if it is None:
        return "fail"
    for lo, hi in BINS:
        if lo <= it <= hi:
            return f"{lo}-{hi}" if lo != hi else str(lo)
    return "fail"


def run_experiment(n_trials=1, seed=0):
    rows = []
    for d, n in DIM_SETS.items():
        dims = [n] * d
        for r in RANKS:
            for noise_scale in NOISE_SCALES:
                for trial in range(n_trials):
                    key = jax.random.PRNGKey(seed + 1000 * trial)
                    it = run_trial(key, dims, r, float(noise_scale), seed=seed + trial)
                    rows.append({
                        "d": d, "rank": r, "noise_scale": float(noise_scale), "trial": trial,
                        "iters_to_tol": it, "bucket": _bucket(it),
                    })
            print(f"d={d}, r={r}: done ({n_trials} trial(s) x {len(NOISE_SCALES)} noise scales)")
    return pd.DataFrame(rows)


BUCKET_COLORS = {
    "0": "#08519c", "1-3": "#3182bd", "4-7": "#9ecae1", "8-10": "#deebf7", "fail": "#bdbdbd",
}


def plot_results(df, out_path):
    fig, axes = plt.subplots(len(DIM_SETS), len(RANKS), figsize=(13, 6), constrained_layout=True)
    for row, d in enumerate(DIM_SETS):
        for col, r in enumerate(RANKS):
            ax = axes[row, col]
            sub = df[(df["d"] == d) & (df["rank"] == r)]
            noise_vals = sorted(sub["noise_scale"].unique())
            props = pd.DataFrame(0.0, index=noise_vals, columns=BIN_LABELS)
            for ns in noise_vals:
                counts = sub[sub["noise_scale"] == ns]["bucket"].value_counts(normalize=True)
                for b in BIN_LABELS:
                    props.loc[ns, b] = counts.get(b, 0.0)

            bottom = np.zeros(len(noise_vals))
            x = np.arange(len(noise_vals))
            for b in BIN_LABELS:
                ax.bar(x, props[b].values, bottom=bottom, color=BUCKET_COLORS[b], label=b, width=0.8)
                bottom += props[b].values

            ax.set_xticks(x)
            ax.set_xticklabels([f"{v:.1e}" for v in noise_vals], rotation=60, fontsize=7)
            ax.set_ylim(0, 1)
            ax.set_title(f"d={d}, r={r}")
            if col == 0:
                ax.set_ylabel("Proportion")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08),
               title="Iterations to tolerance")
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
    df.to_csv(os.path.join(results_dir, "iters_to_tol_vs_noise.csv"), index=False)
    plot_results(df, os.path.join(figures_dir, "iters_to_tol_vs_noise.pdf"))
