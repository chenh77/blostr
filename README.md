# Tensor Ring Decomposition

JAX implementation of tensor ring (TR) decomposition, including a warm-start
initialization scheme and an alternating least squares (ALS) solver. This
repository accompanies our paper (citation to be added).

64-bit precision is required (the TR algorithm uses `complex128`); importing
`src` enables it automatically via `jax.config.update("jax_enable_x64", True)`.

## Structure

- `docs/` — description of the problem and the algorithm.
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
dim, r = [8, 8, 8, 8], [3, 3, 3, 3]

data = generate_tr_data(key, dim, r, noise_sd=0.01)
Qlist = random_cores(key, dim, r)

result = als(data["noisy"], Qlist, max_iter=200)
err = frobenius_error(data["clean"], result["Qlist"])
print(float(err))
```

## Citation

To be added.
