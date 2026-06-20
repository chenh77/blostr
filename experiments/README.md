Scripts reproducing the numerical results of Sections 6 and 7 of the paper.
Each script is self-contained: it runs the experiment, writes a CSV to
`results/`, and (except for `exact_recovery.py`) saves a figure to `figures/`.

- `exact_recovery.py` — exact recovery of BLOSTR on noise-free tensors across
  several orders and ranks.
- `err_vs_iteration.py` — relative error vs ALS iteration, comparing BLOSTR
  vs random initialization under full vs sparse (Delta) observation.
- `err_vs_noise.py` — relative error after a fixed ALS budget (3 sweeps) vs
  noise scale.
- `iters_to_tol_vs_noise.py` — iterations needed to reach a target tolerance
  vs noise scale, bucketed into a stacked bar chart.
- `polytransform.py` — learning polynomial pushforward transformations via
  the method of moments (Section 7.2); BLOSTR + ALS error vs sample size N.

Each script defaults to a single trial per setting (`--n_trials 1`); the
paper averages 100 trials with std-dev/IQR bands. Pass `--n_trials N` to
reproduce that averaging, e.g.:

```bash
python err_vs_iteration.py --n_trials 20
```
