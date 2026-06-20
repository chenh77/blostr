"""
Exact recovery of BLOSTR on noise-free tensors (Section 6).

For each (dims, rank) setting, generates a random tensor ring tensor (cores
i.i.d. N(0, 10^2)), recovers it with the finite-step decomposition
`one_step_TR_decomposition`, and reports the Frobenius reconstruction error.

Usage:
    python exact_recovery.py
"""

import os
import sys

import numpy as np
import pandas as pd
import jax

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import generate_tensor_ring, one_step_TR_decomposition, frobenius_error

SETTINGS = [
    {"dims": [12, 5, 6, 7, 10], "r": 3},
    {"dims": [10, 10, 10, 10, 10], "r": 2},
    {"dims": [20, 20, 20, 20, 20], "r": 2},
    {"dims": [20, 20, 20, 20, 20], "r": 4},
    {"dims": [10, 10, 10, 10, 10, 10], "r": 2},
    {"dims": [10, 10, 10, 10, 10, 10, 10], "r": 2},
]


def run_experiment(settings=SETTINGS, seed=1234, signal_sd=10.0):
    rows = []
    for setting in settings:
        dims, r = setting["dims"], setting["r"]
        key = jax.random.PRNGKey(seed)
        T = generate_tensor_ring(key, dims, [r] * len(dims), signal_sd=signal_sd)

        Q_hat = one_step_TR_decomposition(np.array(T), r1=r, r2=r, seed=seed)
        abs_err = float(frobenius_error(T, Q_hat, relative=False))
        rel_err = float(frobenius_error(T, Q_hat, relative=True))

        rows.append({
            "n": str(dims), "r": str([r] * len(dims)),
            "frobenius_error": abs_err, "relative_error": rel_err,
        })
        print(f"n={dims}, r={r}: ||T - That||_F = {abs_err:.3e}, "
              f"relative = {rel_err:.3e}")

    df = pd.DataFrame(rows)
    return df


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out_dir, exist_ok=True)

    df = run_experiment()
    df.to_csv(os.path.join(out_dir, "exact_recovery.csv"), index=False)
    print()
    print(df.to_latex(index=False, float_format="%.2e"))
