# BLOSTR: Tensor Ring Decomposition via Blockwise Simultaneous Diagonalization

JAX implementation of BLOSTR, a finite-step tensor ring (TR) decomposition
method, together with a robust noisy variant that couples the BLOSTR
initialization with alternating least squares (ALS). This repository
accompanies the paper ["A Provably Efficient Method for Tensor Ring
Decomposition and Its Applications"](https://arxiv.org/abs/2512.01016); see
`docs/algorithm.md` for a summary of the problem setting and the exact
decomposition algorithm.

64-bit precision is required (the TR algorithm uses `complex128`); importing
`src` enables it automatically via `jax.config.update("jax_enable_x64", True)`.

## Structure

- `docs/` — problem setting and algorithm description (`algorithm.md`).
- `src/` — core library: data generation, warm-start initialization, ALS, and
  error metrics.
- `experiments/` — scripts reproducing the experiments in the paper.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
import jax
from src import generate_tr_data, random_cores, als, frobenius_error

key = jax.random.PRNGKey(0)
dim, r = [10, 10, 10, 10], [3, 3, 3, 3]

data = generate_tr_data(key, dim, r, noise_sd=0.01)
Qlist = random_cores(key, dim, r)

result = als(data["noisy"], Qlist, max_iter=200)
err = frobenius_error(data["clean"], result["Qlist"])
print(float(err))
```

## Reproducing the paper's experiments

See `experiments/README.md`. Each script reproduces one table/figure from
Sections 6-7 and can be run directly, e.g.:

```bash
cd experiments
python exact_recovery.py
python err_vs_iteration.py
```

## Citation

Han Chen, Sitan Chen, Anru R. Zhang. *A Provably Efficient Method for Tensor
Ring Decomposition and Its Applications.* arXiv:2512.01016, 2025.
https://arxiv.org/abs/2512.01016
