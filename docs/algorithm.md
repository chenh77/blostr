# Problem Setting and Algorithm

## Tensor ring decomposition

An order-$d$ tensor $\mathcal{T} \in \mathbb{C}^{n_1 \times \cdots \times n_d}$ admits a
**tensor ring (TR) decomposition** of rank $r$ if there exist cores
$\mathcal{Q}_k \in \mathbb{C}^{n_k \times r \times r}$, $k = 1, \dots, d$, such that

```
T(a_1, ..., a_d) = tr{ Q_1[a_1] Q_2[a_2] ... Q_d[a_d] },   for all (a_1, ..., a_d)
```

where `Q_k[a_k]` denotes the $a_k$-th $r \times r$ slice of the $k$-th core. TR
decomposition closes the tensor-train chain into a ring by contracting the
first and last cores through a trace, which removes the boundary-rank
constraints of tensor trains and makes the representation invariant to
circular shifts of the mode order. Compared to CP and Tucker decompositions,
which can require exponentially many parameters for high-order tensors, TR
needs only $O(r^2 \sum_k n_k)$ parameters.

The cores are not uniquely determined by $\mathcal{T}$: for any invertible
$r \times r$ matrices $L_1, \dots, L_d$, replacing each $\mathcal{Q}_k$ by a
suitably gauge-transformed core leaves the trace — and hence $\mathcal{T}$ —
unchanged. Decomposition algorithms can therefore only hope to recover the
cores up to this gauge equivalence.

## BLOSTR: finite-step exact decomposition

`src/init.py`'s `one_step_TR_decomposition` implements **BLOSTR** (Blockwise
Simultaneous diagonalization for Tensor Ring decomposition), a deterministic,
finite-step algorithm for *exact* TR decomposition. It assumes:

- every mode size satisfies $n_k \geq r^2$, and
- the cores are generic, i.e. drawn from a measure absolutely continuous with
  respect to the Lebesgue measure (true with probability 1 for random Gaussian
  cores).

Under these conditions BLOSTR recovers the exact cores (up to gauge) from only
$O(r^2 \sum_k n_k)$ tensor entries — matching the number of free parameters,
and hence sample-optimal — in four steps:

1. **Spectral probes.** Two pairs of "middle" index slices of the tensor are
   fixed, producing matrices whose nonzero eigenvalues have multiplicity $r$
   and whose eigenvectors are block-structured copies of the first core's
   unfolding. Two such probes are computed, each via an SVD-based
   eigendecomposition of a rank-$r^2$ matrix built from two tensor slices.
2. **Block identification / gauge fixing.** Comparing the two eigenbases
   exposes an $r \times r$ block structure that is used to solve for, and fix,
   the residual gauge freedom (constrained k-means clustering is used in
   practice to group near-degenerate eigenvalues into the $r$ blocks robustly
   under finite-precision arithmetic).
3. **Recover the first core.** The gauge-fixed eigenbasis is reshaped directly
   into the first TR core.
4. **Circular permutation.** The remaining cores are recovered sequentially by
   exploiting the fact that circularly shifting a tensor's modes corresponds
   to circularly shifting its TR cores, so each subsequent core is solved for
   via a single additional slice and a pseudo-inverse.

The dominant cost is the eigendecomposition in step 1, giving an overall
runtime of $O\big((\sum_k n_k) r^4\big)$ — polynomial in every problem
parameter.

## Noisy / robust variant

Real observations are perturbed, so `src/als.py` and `src/sparse.py`
implement a robust variant that uses BLOSTR purely as a warm start: the cores
recovered above initialize alternating least squares (ALS), which then
refines the fit against either the full tensor (`als`/`als_with_errors`) or a
sparse observation pattern matching BLOSTR's optimal sample complexity
(`build_delta_mask`/`als_masked_with_errors`). This combination converges
faster and more accurately than ALS from a random initialization — see
`experiments/err_vs_iteration.py`, `experiments/err_vs_noise.py`, and
`experiments/iters_to_tol_vs_noise.py`.

## Reference

Han Chen, Sitan Chen, Anru R. Zhang. *A Provably Efficient Method for Tensor
Ring Decomposition and Its Applications.* https://arxiv.org/abs/2512.01016
