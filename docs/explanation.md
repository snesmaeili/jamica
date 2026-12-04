# Understanding jamica

jamica is a native Python implementation of **Adaptive Mixture Independent Component Analysis (AMICA)**, an ICA algorithm originally developed at the University of California, San Diego (UCSD) for blind source separation of EEG and other multichannel signals.

Unlike many ICA algorithms that assume a single statistical model for all sources, AMICA models each source using a **mixture of generalized Gaussian distributions** and can optionally fit **multiple ICA models** to account for non-stationary recordings.

______________________________________________________________________

## Independent Component Analysis

Independent Component Analysis (ICA) seeks to recover statistically independent latent sources from observed mixtures.

Given an observed signal

```text
X = AS
```

where

- X is the observed data,
- A is an unknown mixing matrix,
- S contains the latent independent sources,

ICA estimates an unmixing matrix

```text
W ≈ A⁻¹
```

such that

```text
S = WX.
```

In EEG, ICA is commonly used to separate brain activity from artifacts such as eye blinks, muscle activity, and cardiac signals.

______________________________________________________________________

## What makes AMICA different?

Most ICA algorithms assume that each source follows a fixed probability distribution.

AMICA instead models each source as a mixture of generalized Gaussian distributions, allowing it to adapt to a much wider range of source characteristics.

Key features include:

- adaptive source density estimation
- natural-gradient optimization
- optional Newton optimization for faster convergence
- optional outlier rejection
- support for multiple ICA models

These capabilities have made AMICA one of the strongest-performing ICA methods for EEG source separation.

______________________________________________________________________

## jamica

jamica brings AMICA into the modern scientific Python ecosystem.

It provides:

- a fully native Python implementation
- optional JAX acceleration for CPU and GPU execution
- integration with MNE-Python
- reproducible APIs for research workflows
- compatibility with the broader Scientific Python ecosystem

The goal is not only to reproduce the original algorithm but also to make it easier to understand, extend, and integrate into modern neuroimaging pipelines.

______________________________________________________________________

## Choosing an interface

jamica provides two primary interfaces.

### MNE-Python interface

For EEG analysis with MNE, use:

```python
from jamica import fit_ica
```

This returns a standard `mne.preprocessing.ICA` object that integrates directly with existing MNE workflows.

### Native jamica interface

For NumPy arrays or custom pipelines, use:

```python
from jamica import Amica, AmicaConfig
```

This provides direct access to the AMICA algorithm and all configuration options.

______________________________________________________________________

## Numerical precision (`dtype`)

`AmicaConfig.dtype` selects between three precision modes:

- `"float64"` (default): double precision throughout preprocessing, E-step, M-step, and convergence tracking.
- `"mixed"`: stores whitened data and evaluates per-chunk E-step GGD terms in `float32`, while accumulating per-sample log-likelihoods, weighted data sums, cross-block sufficient statistics, M-step updates, Newton steps, and convergence checks in `float64`. On GPU, `"mixed"` explicitly requests full IEEE `float32` precision (`jax.lax.Precision.HIGHEST`) on E-step matrix multiplications to avoid TF32 truncation.
- `"float32"`: single precision throughout, leaving JAX's default matrix multiplication precision unchanged.

### `dtype="float32"` and TF32 on NVIDIA GPUs

On NVIDIA GPUs (Ampere, Hopper, and newer architectures), JAX defaults `float32` matrix multiplications to TensorFloat-32 (TF32, 10-bit mantissa). Because `"mixed"` requests `jax.lax.Precision.HIGHEST` on E-step matrix multiplications while `"float32"` uses JAX's default precision, `"float32"` fits on these GPUs are subject to TF32 rounding noise in the E-step projections and gradient products.

On 64-channel real EEG (`ds004505`, 785,328 samples, `pcakeep=64`, 1,000-iteration cap), `"float32"` fits stopped early at 511–551 iterations on an H100 MIG 3g.40gb slice (final log-likelihood `1.8e-3`–`2.1e-3` below `"float64"`) and 423 iterations on a full H100 (final log-likelihood `6.4e-3` below `"float64"`), whereas both `"mixed"` and `"float64"` reached 1,000 iterations on both setups with final log-likelihoods within `3e-6` of each other.

For GPU workloads, prefer `"mixed"` (or `"float64"`) when accuracy matters, and use `"float32"` for maximum throughput only when lower accuracy and earlier stopping are acceptable.

### Disabling TF32 for `dtype="float32"`

If you need pure `"float32"` without TF32 truncation on NVIDIA GPUs, you can override JAX's default matrix multiplication precision globally before running a fit:

```python
import jax

jax.config.update("jax_default_matmul_precision", "highest")
```

or via the environment variable `JAX_DEFAULT_MATMUL_PRECISION=highest` (both behave identically).

On a full NVIDIA H100, enabling `"highest"` matmul precision eliminates the TF32 error in single-step `"float32"` computations:

- In `compute_chunk_stats` (`16 x 2,048` `float32` inputs), `gy_partial` relative error against `float64` drops from `3.37e-4` (default TF32) to `7.2e-8`–`7.5e-8`, matching `"mixed"`.
- On a 1-iteration `ds004505` fit (`pcakeep=64`, `do_newton=False`, `chunk_size=None`, `estep="auto"` and `"fused"`), `|ΔLL|` against `float64` drops from `1.61e-4` to `2.5e-7`–`4.1e-7`, and the relative error on `W` drops from `2.90e-7` to `1.28e-7` (the `float32` storage floor for `W`).

Pure `"float32"` with `"highest"` matmul precision still has an accuracy limit compared with `"mixed"`, because parameter storage, sufficient-statistic accumulation, log-likelihood tracking, M-step updates, and Newton steps remain in `float32`. On the same 1-iteration `ds004505` check, `"mixed"` keeps relative `W` error at `~3.0e-10`; over 1,000 iterations on a full H100, pure `"float32"` with `"highest"` still accumulated 36–70 log-likelihood decreases (finishing `1.1e-5`–`3.1e-5` below `"float64"`, with one run stopping early at 864 iterations), whereas `"mixed"` had 9 decreases (vs. 8 for `"float64"`), reached 1,000 iterations within `2.2e-6` of `"float64"`, and ran at nearly the same per-iteration speed (`2.62 ms/iter` vs. `2.59–2.60 ms/iter`).

______________________________________________________________________

## Numerical validation

jamica reproduces the Fortran AMICA 1.7 reference on single-model fits. Final log-likelihoods, unmixing matrices and adaptive-density parameters agree closely across `K=1` and `K=3` density terms, under both Newton and natural-gradient updates, and on a 100-iteration audit on real EEG.

### Reproducing the parity numbers

The reference was a **patched** AMICA 1.7. Stock 1.7 does not converge on these fixtures; three corrections were required, including a generalized-Gaussian score exponent fix. Comparing against an unpatched upstream build will not reproduce these numbers, so start from the patched source and its Docker build in [`jamica-benchmark/fortran/`](https://github.com/snesmaeili/jamica-benchmark/tree/main/fortran).

### What the parity fixtures cover

They cover single-model fits. Multi-model agreement with Fortran, long high-dimensional runs, and likelihood-based sample rejection are not measured against the reference build; rejection follows the reference procedure, but its equivalence was not verified numerically.

Agreement across devices is close in aggregate rather than component by component. Two fits reaching the same likelihood can still differ in individual component subspaces, so check component identity if you move an analysis between CPU and GPU part-way through.

Protocols, cross-implementation comparisons, and the manuscript's figures and tables are in [jamica-benchmark](https://github.com/snesmaeili/jamica-benchmark).

______________________________________________________________________

## References

- Palmer JA, Kreutz-Delgado K, Makeig S. AMICA: An Adaptive Mixture of Independent Component Analyzers with Shared Components. 2011.
- Palmer JA, Makeig S, Kreutz-Delgado K, Rao BD. Newton Method for the ICA Mixture Model. ICASSP, 2008.
- Delorme A, et al. Independent EEG Sources Are Dipolar. PLOS ONE, 2012.
