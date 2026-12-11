# Changelog

<!-- towncrier release notes start -->

## [0.4.0](https://github.com/snesmaeili/jamica/releases/tag/v0.4.0) (2026-12-11)

### Enhancements

- Added opt-in mixed-precision mode (`AmicaConfig(dtype="mixed")`) that stores
  whitened data and evaluates per-chunk E-step GGD terms in `float32` while
  accumulating per-sample log-likelihoods, weighted data sums, cross-block
  sufficient statistics, M-step updates, Newton steps, and convergence tracking
  in `float64`. For `num_models > 1`, each model's `log |det(W)|` is added per
  sample in `float32` (for per-sample model posteriors), whereas
  `log |det(sphere)|` (and `log |det(W)|` for `num_models == 1`) is added once in
  `float64`. Sample-rejection log-likelihood passes and post-fit multi-model
  posteriors run in `float64` on `float32`-rounded data; under `chunk_size="auto"`
  their blocks are sized by the `float64` memory estimate. For single-model mixed fits with `do_reject=True`
  and no chunking, weighted data-sum accumulation is blocked internally to remove
  a transient `float64` copy of the whitened data (overall fit peak memory is
  unchanged, as E-step temporaries dominate the peak). Near convergence,
  `float32` E-step noise can cause `"mixed"` fits to terminate via the `minlrate`
  stop on some data (LL decreases halve the learning-rate ceiling every
  `max_decs` decreases until `lrate <= minlrate`; 82 decreases under defaults)
  rather than through `min_dll`. On `ds004505` sub-01 (1,000 iterations), full
  `float32` precision (CPU job 8260983; GPU job 8348495 with
  `jax_default_matmul_precision="highest"`) ran all 1,000 iterations with 8-9 LL
  decreases, matching `float64` (8 decreases), whereas GPU TF32 (job 8348495)
  stopped at 410-433 iterations with final LL about `6e-3` below `float64`. On a
  toy `6 x 5,000` dataset (job 8348495), full `float32` precision still stopped
  via `minlrate` after 82 LL decreases at 903-939 iterations, while GPU TF32
  stopped at 293-1,015 iterations with final LL `0.0009`-`0.0011` lower across
  all 4 cases. TF32 on GPU made the `minlrate` stop much earlier and lowered the
  final LL; this release removes the TF32 effect by requesting
  `jax.lax.Precision.HIGHEST` on mixed-mode GPU E-step matrix multiplications.
  The default `dtype="float64"` is unchanged.
- Batched EM iterations inside `jax.lax.scan` blocks on the JAX fused single-model
  and multi-model solver paths, reducing Python host dispatch and synchronization
  overhead while remaining bit-identical on CPU to the previous single-step loop
  across phase transitions, sample rejection, mid-block convergence, NaN/Inf
  recovery, and checkpoint boundaries. With scan batching active,
  `AmicaResult.iteration_times` and `AmicaResult.elapsed_times` report per-block
  averages (and linearly interpolated cumulative times) within multi-step blocks,
  while iteration 0, Newton-phase entry, the first masked iteration after sample
  rejection, and rejection/checkpoint boundaries remain single-iteration
  measurements. Added a register-resident Pallas/Triton GPU generalized-Gaussian
  E-step kernel for single-model fits (extended to multi-model fits by a later
  change in this release), tiling samples in registers without
  materializing `(n_comp, n_mix, n_samples)` intermediates or per-component
  log-likelihood arrays in device memory (with lazy feature detection and zero new
  dependencies). GPU execution is controlled through `AmicaConfig.estep`: `"auto"`
  (default) uses the GPU kernel for eligible fits whose data reside on a GPU
  and the XLA fused E-step otherwise (CPU and NumPy fits);
  `"fused"` always uses the XLA fused E-step and never dispatches to the GPU
  kernel (identical to `"auto"` on CPU and NumPy); and `"classic"` keeps the
  reference eager/classic path and never uses the GPU kernel. Calling `Amica.fit`
  on a single-device JAX array now runs on that array's device.
  `chunk_size="auto"` now follows `jax.default_device` when one is set. Results
  remain bit-identical on CPU to the previous single-step loop. On GPU, results
  from both `estep="fused"` (scan loop only) and `estep="auto"` (scan loop + GPU
  kernel) differ at rounding level from the previous single-step loop, so the
  stopping iteration can change; mixed-precision fits on GPU can also stop at a
  different iteration (the TF32 part of that cause is removed by the
  `jax.lax.Precision.HIGHEST` fix listed under Bug Fixes).
- Deferred importing `jamica._pallas_ggd` (and therefore
  `jax.experimental.pallas` / `jaxlib.triton`) until the GPU `estep="auto"` path
  actually executes, moving the lightweight `array_is_on_gpu` helper into
  `jamica.backend`. `import jamica` and CPU or NumPy fits no longer import Pallas,
  saving ~7.4 MiB at import time while leaving GPU dispatch and behavior
  unchanged.
- Eliminated the second XLA compilation at `newt_start` on JAX fits with
  `do_newton=True` by passing static `compute_newton=do_newton` across the whole
  fit and letting the M-step's existing `lax.cond` switch on `iteration >= newt_start` inside a single compiled scan graph (while still skipping Newton
  accumulators statically when `do_newton=False`, and skipping them per-iteration
  on the eager NumPy fallback). This cuts large XLA compilations from 2 to 1,
  reduces peak RSS and total fit time, and keeps results bit-for-bit identical.
- Extended the register-resident Pallas/Triton GPU generalized-Gaussian E-step to
  multi-model fits (`num_models > 1`). Under `AmicaConfig(estep="auto")` on GPU
  (when Triton is available, `1 <= num_mix_comps <= 8`, and chunk length >= 256),
  multi-model fits now evaluate per-model source log-likelihoods and posterior-weighted
  sufficient statistics in registers via a two-pass kernel without materializing
  `(num_models, n_components, num_mix_comps, n_samples)` intermediates in device
  memory. `estep="fused"`, `estep="classic"`, CPU, and NumPy fits continue to use
  the existing XLA/NumPy multi-model paths unchanged.
- Preprocessing (`compute_mean`, `compute_covariance`, `apply_sphering`, and
  `preprocess_data`) now streams over 32,768-sample chunks in NumPy without
  allocating full centered data copies or transferring raw sensor data before PCA
  reduction. Mixing-matrix inversion in the M-step now uses LU `inv` with a
  residual-guarded SVD `pinv` fallback, batched across models for multi-model
  fits. Blocked E-step loops now hoist per-iteration `log |det(W)|`, GGD
  normalizing weights, and the unweighted whitened-data sum, skip Newton curvature
  accumulators before `newt_start` or when `do_newton=False`, and chunk
  single-model sample-rejection log-likelihood passes when chunking is active.
  With the default `sphere_type="zca"`, fit results are identical up to rounding to
  those of the code before this change (differences can grow during Newton steps). With
  `sphere_type="pca"`, chunked covariance summation order can flip the sign of an
  eigenvector, flipping the sign of a whitened channel so the fit can return the
  same components in a different order and with different signs.
- Scaled the `chunk_size="auto"` E-step target block on the NumPy fallback
  (`not HAS_JAX`) by component count `C` via
  `B = clamp(largest power of 2 <= 32768 // C, 512, 4096)` (`C <= 8 -> 4096`,
  `9 <= C <= 16 -> 2048`, `17 <= C <= 32 -> 1024`, `C >= 33 -> 512`), so `C * B`
  bounds the unfused `(10K + 3) * C * B` NumPy E-step workspace while keeping
  enough work per NumPy call at low component counts. JAX CPU auto-blocking
  (`_CPU_TARGET_BLOCK = 4096`) and explicit integer `chunk_size` overrides are
  unchanged.
- Single-model and multi-model E-steps now share a vectorized generalized-Gaussian
  kernel in `jamica._ggd` that removes nested `vmap` loops and eliminates
  redundant `log`/`exp` passes via algebraic identities. Fixed-shape fits with
  `update_rho=False` and `rho=1.0` or `rho=2.0` now specialize without evaluating
  `log` or `exp` for `|y|^rho`. Multi-model fits now use a single compiled graph
  with in-graph `fori_loop` time blocking on CPU, matching the single-model path.
  Fit results are identical up to rounding to those of the code before this
  change; differences can grow during Newton steps.
- Updated `chunk_size="auto"` VRAM estimation on GPU to account for the
  register-resident single-model Pallas/Triton E-step kernel (`estep="auto"`,
  `num_models=1`, `1 <= num_mix_comps <= 8`, and `n_samples >= 256` with Triton
  available). Because that kernel keeps per-mixture `(n_comp, n_mix, n_samples)`
  intermediates in on-chip registers rather than device memory, auto-chunking now
  sizes eligible GPU fits against their `O(n_components)` hot-buffer footprint,
  avoiding unnecessary chunking on typical EEG recordings while still chunking
  very large recordings. On kernel-sized fits, sample-rejection log-likelihood
  passes get their own chunk size from the XLA estimate in state dtype (so for
  `dtype="mixed"`, rejection passes are now sized with the `float64` XLA estimate
  rather than `float32`). CPU, NumPy, multi-model, `estep="fused"`,
  `estep="classic"`, and `num_mix_comps > 8` fits keep the existing memory
  estimate unchanged.
- `fit_ica()` and `AmicaICA` now accept a `float` `n_components` in `(0, 1)` to
  select PCA components by cumulative explained variance. `fit_ica()` and
  `AmicaICA` now accept channel-name lists, channel-type lists, and boolean masks
  in `picks`. `fit_ica()` and `AmicaICA` now also accept
  `reject_by_annotation='omit'` and `None`. `AmicaICA.get_model_probabilities()`
  now accepts an optional `chunk_size` keyword argument and defaults to
  memory-bounded chunked evaluation. `AmicaResult.to_mne()` now accepts
  `model_idx` to export any model from a multi-model fit.

### Bug Fixes

- Cleaned up unreachable accumulator paths, guarded import-time backend side
  effects, and fixed physical-scale preprocessing, persistence, metrics, and
  visualization bugs. Removed unused `mu_denom_gt2` / `beta_denom_gt2`
  accumulators and `rho > 2` branches (unreachable under `maxrho <= 2.0`), added
  `JAMICA_NO_XLA_FLAGS` / `JAMICA_NO_CACHE` guards while respecting an explicit
  `JAX_ENABLE_X64=0` (and raising `RuntimeError` in `Amica.fit` if
  `dtype="float64"` is requested when x64 is disabled), made `mineig` scale-aware
  so Volt EEG and Tesla MEG data whiten without false flat-channel errors, fixed
  `Amica.transform` / `inverse_transform` for nonzero `c_` and multi-model fits,
  fixed `Amica.save` / `load` round-trip persistence in jamica's binary directory
  format for `pcakeep < n_channels`, `data_scale != 1`, and `num_models > 1`,
  fixed `source_kurtosis` (`axis=-1`) and multi-model / `data_scale` handling in
  `jamica.viz`, and repaired malformed docstrings in `jamica.likelihood` and
  `jamica.config`.
- Fixed `AmicaResult.to_mne()` corrupting `unmixing_matrix_` via an erroneous
  column-norm division, and accounted for model center `c_` and `data_scale`.
  Consolidated MNE `ICA` construction across `AmicaResult.to_mne()`, `fit_ica()`,
  `get_model_ica()`, and `AmicaICA` into a shared internal builder. Folded
  per-model centers `c_h` into `pca_mean_` in `fit_ica()` and `get_model_ica()`
  without double-folding. Applied `reject` and `flat` to `mne.Epochs` inputs in
  `fit_ica()` and `AmicaICA`, setting dropped epochs to `False` in
  `fit_sample_mask_` and `NaN` in `model_posteriors_`. Raised a clear `ValueError`
  when all samples or epochs are excluded by rejection criteria. Matched channels
  by name in `AmicaICA.get_model_probabilities()` so reordered or extra channels
  work and missing channels raise `ValueError`. Fixed `AmicaICA.save()` failing
  under HDF5 when `random_state` is a NumPy `Generator` or `RandomState` by
  storing `None` in the saved metadata.
- Fixed solver learning-rate scheduling, Newton fallback step sizing, sample
  rejection timing, near-zero `mu` denominator sign handling, and multi-model
  state guards. `newt_start` and `rejstart` now use 1-based iteration counts,
  `numdecs` is cumulative across likelihood increases and resets at `newt_start`,
  likelihood decreases decay `lrate` and `rholrate` on the same iteration, non-PD
  Newton fallbacks cap `lrate` at `lrate0`, and pre-M-step convergence checks
  (`min_dll`, `minlrate`, and `use_grad_norm` / `min_grad_norm`) ensure early
  stops return parameters matching `log_likelihood[-1]`. Sample rejection now
  evaluates per-sample log-likelihoods on pre-update parameters, `mu_denom_le2`
  stays non-negative for small negative scaled sources, and multi-model fits guard
  all state outputs against NaN/Inf while honoring `update_{alpha,mu,beta,rho}`.
- Request `jax.lax.Precision.HIGHEST` on GPU `float32` E-step matrix
  multiplications (both single-model and multi-model accumulators) in
  `dtype="mixed"` mode so GPUs that default to 10-bit TF32 preserve full 24-bit
  IEEE `float32` precision, preventing premature `minlrate` termination and lower
  final log-likelihood from TF32 truncation noise.
- Resolved `chunk_size="auto"` after whitened data are placed on their target
  device, using `data_white`'s actual device placement (`array_is_on_gpu`) and
  concrete GPU device for `memory_stats()` queries rather than inferring the
  device from JAX's global default backend. CPU-placed fits on GPU hosts now use
  CPU cache blocking and system-RAM sizing, and multi-GPU fits query the VRAM
  budget of the specific GPU holding the data.
- Sized all auxiliary XLA passes under `chunk_size="auto"` — single-model and
  multi-model sample-rejection log-likelihood passes and post-fit multi-model
  posteriors — using the XLA memory estimate in state dtype whenever either their
  path (XLA vs. GPU kernel) or their dtype (`float64` vs. `float32` in
  `dtype="mixed"`) differs from what sized the E-step. Previously, non-kernel
  `dtype="mixed"` fits and multi-model `dtype="mixed"` fits reused the `float32`
  E-step chunk size for these `float64` passes, roughly doubling their peak
  temporary allocation relative to the memory budget. Explicit integer and `None`
  `chunk_size` values continue to be forwarded unchanged.
- `Amica.fit(..., init_params=...)` now accepts an optional `"A"` (whitened mixing
  matrix) together with `init_weights`. Resuming from a saved fit with both
  restores `W`, `A` and the mixture parameters exactly (the data mean `c` is not
  restored). A resumed fit restarts the iteration counter and the learning-rate
  schedule, so a 50 + 50 iteration resume reproduces a single 100-iteration fit
  exactly only when these do not matter (`do_newton=False`, `do_mean=False`,
  `lratefact=1.0` and `rholratefact=1.0`, as in the test). Without `"A"`, `A` is still rebuilt as
  `pinv(W)`, whose rounding error can grow over later iterations.
- `apply_sphering` writes each block into the output array, which lowers peak memory when `n_samples <= 32,768`; results are bit-identical.
- `fit_ica()` and `AmicaICA` fitted on Raw data used every sample unless `reject` or `flat` was set, so spans annotated as bad entered the decomposition, unlike `mne.preprocessing.ICA.fit()`. Both now take `reject_by_annotation=True` and leave those spans out of the fit and out of `fit_sample_mask_`; pass `reject_by_annotation=False` for the previous behaviour. The new parameter comes before `verbose`, so pass `verbose` by keyword.

### API Changes

- Removed the developer profiling tools from the installed `jamica.benchmark`
  package; benchmarking and profiling scripts now live in
  [jamica-benchmark](https://github.com/snesmaeili/jamica-benchmark). ([#56](https://github.com/snesmaeili/jamica/pull/56))

- Fits do not reproduce 0.3.0 results bit for bit. The solver schedule fixes
  (`newt_start` and `rejstart` counted from 1, cumulative `numdecs`, learning-rate
  decay on the same iteration, capped Newton fallback steps) and reordered
  floating-point operations change the optimisation path. On an 8-source
  synthetic test (20,000 samples, 300 iterations, NumPy backend, same seed),
  0.4.0 recovered the same components as 0.3.0 (smallest matched cosine
  0.99999999) with a relative difference of 4.5e-5 in the unmixing matrix. In the
  MNE-Python wrappers, `fit_ica()` and `AmicaICA` also leave out bad-annotated
  spans by default and decimate by striding, which changes the samples a fit
  uses (see Bug Fixes and API Changes).

- Removed unused configuration flags and legacy environment variable aliases, and
  made optional preprocessing arguments keyword-only:

  - Removed `AMICA_NO_JAX` and `AMICA_XLA_SCHED`; use `JAMICA_NO_JAX` and
    `JAMICA_XLA_SCHED` instead.
  - Removed unused `AmicaConfig.do_pca`; control dimensionality reduction with
    `AmicaConfig.pcakeep` and `AmicaConfig.mineig`.
  - Removed unused `AmicaConfig.do_approx_sphere` and the `do_approx` parameter
    on `compute_sphering_matrix` / `preprocess_data`; select whitening mode via
    `sphere_type` (`"pca"` or `"zca"`).
  - Made all parameters after `cov` in `compute_sphering_matrix` and after `data`
    in `preprocess_data` keyword-only so stale positional calls raise `TypeError`.

- Removed unused internal compatibility modules, helpers, and attributes:
  `jamica.binary` (`BinaryAmica`), `jamica.backend.get_array_module`,
  `jamica.backend.ensure_numpy`, `jamica.backend.optional_jit`,
  `jamica.likelihood.compute_loglik_chunk`,
  `jamica.likelihood.compute_multimodel_loglikelihood`,
  `jamica.updates.compute_natural_gradient`,
  `jamica.updates.update_model_weights`, and the inert `Amica.rng` attribute.

- Switched `decim` in `fit_ica()` and `AmicaICA` from `scipy.signal.decimate` FIR
  filtering to MNE-style strided slicing (`::decim`), matching
  `mne.preprocessing.ICA.fit()` and avoiding FIR ringing across epoch or
  `BAD`-annotation boundaries. `AmicaICA.fit_sample_mask_` now marks only the
  retained strided samples `True` (so `fit_sample_mask_.sum()` matches the number
  of samples passed to AMICA), while `AmicaICA.model_posteriors_` remains finite
  across all non-rejected grid points.

### Documentation

- The FAQ and the upgrade guide state that the Pallas/Triton E-step kernel needs an NVIDIA GPU of compute
  capability 8.0 (Ampere) or newer. With the default `estep="auto"`, a fit that selects the kernel (1 to 8
  mixture components and at least 256 samples per block, data on the GPU) fails
  inside XLA on an older card instead of falling back; pass `estep="fused"` on such GPUs.
- Added an upgrade guide for users of 0.3 (`docs/migration.md`): removed options
  and their replacements, changed defaults in the MNE-Python wrappers, and why
  results differ slightly from 0.3.0.
- Document `dtype="mixed"` default-stopping behavior (`minlrate` termination from `float32` E-step log-likelihood quantization noise, measured `ds004505` H100 agreement against `float64`, and the `float64` continuation recipe using `init_weights` and `init_params` including `"A"`), update `test_fit_mixed_default_stopping_matches_float64` to check cross-platform Amari and `|ΔLL|` parity alongside dedicated single- and multi-model `float64` LL-summation regression tests, and allow up to 2 ULP on JAX CPU for `rho_numer` in `test_accumulate_stats_blocked_is_exact` due to XLA FMA contraction while keeping the other 11 `ChunkStats` fields bit-exact.
- Document that `AmicaConfig(dtype="float32")` uses JAX's default TF32 (10-bit
  mantissa) matrix multiplication on NVIDIA Ampere/Hopper and newer GPUs—unlike
  `dtype="mixed"`, which requests full IEEE `float32` precision
  (`jax.lax.Precision.HIGHEST`) on E-step matrix multiplications—along with the
  measured convergence impact on `ds004505`, guidance to prefer `"mixed"` for
  GPU accuracy, and the behavior and remaining `float32` accumulation limits of
  `jax_default_matmul_precision="highest"` /
  `JAX_DEFAULT_MATMUL_PRECISION=highest`.

### Miscellaneous

- Added a non-blocking CPU, NumPy BLAS/LAPACK configuration, and threadpoolctl
  diagnostic step before `pytest` in the GitHub Actions test workflow.
- Skipped multi-model scan bit-exact parity tests in `tests/test_scan_loop.py`
  on GPU unless `XLA_FLAGS="--xla_gpu_deterministic_ops=true"` is set, replacing
  the flaky non-deterministic tolerance fallback in `_assert_multimodel_scan_parity`
  so bit-exact parity is asserted on CPU and deterministic GPU runs without
  spurious failures from non-deterministic GPU parallel reductions.
- The `jamica/` package of this release is identical to commit `0820572`
  (`08205729a8cddd27d8b2d010668cc8ca2bcbc769`), the version run by the benchmark
  campaign of the jamica manuscript. That commit still reported its version as
  0.3.0 because the version string had not yet been raised; only release
  metadata and documentation changed between it and this release.
- Updated GPU-sensitive tests so the full test suite runs cleanly under `pytest --backend=gpu` without `--xla_gpu_deterministic_ops`: kept bit-exact blocked-sum checks on CPU/NumPy with a `1e-12` float64 reduction tolerance on GPU, pinned the XLA E-step memory-estimate test to `estep="fused"`, restricted the `_weighted_data_sum` block-size memory-analysis check to CPU where XLA does not fuse both block sizes to a constant buffer, stripped `JAX_PLATFORM_NAME` alongside `JAX_PLATFORMS` in `test_backend_env_var_guards`, and matched `jax.lax.Precision.HIGHEST` on `float32` matmuls in the Pallas mixed-precision log-likelihood test. Documented GPU test invocation and cluster `XLA_FLAGS` setup in `CONTRIBUTING.md`.
- Updated `scripts/regression_vs_ref.py` to gate unmixing matrices by matrix
  Frobenius relative error (`||W_cur - W_ref||_F / ||W_ref||_F <= 1e-4`, keeping
  the entrywise ratio as informational output) and relaxed the log-likelihood
  relative tolerance to `1e-8` against the manuscript-validated `450a63cd`
  baseline, fixed `--python` symlink resolution for `uv`/venv interpreters, and
  added a Linux NumPy regression-gate job on pull requests.
- Updated the release metadata for 0.4.0: the author list, abstract and
  description in `CITATION.cff` and `.zenodo.json`, related identifiers for the
  documentation and the benchmark repository, and a README citation section
  that separates the concept DOI (all versions) from the version DOI of each
  release.

## [0.3.0](https://github.com/snesmaeili/jamica/releases/tag/v0.3.0) (2026-08-28)

### Enhancements

- `AmicaICA.save()` writes a whole multi-model fit to HDF5 and `read_amica_ica()` reads it back, restoring the per-model `mne.preprocessing.ICA` views along with each child's `exclude` and `labels_`. A FIF file holds one unmixing matrix and so cannot represent a mixture; HDF5 is used through the same MNE helper that `EOGRegression` uses, and needs the optional `h5io` dependency (`pip install "jamica[hdf5]"`). `AmicaICA.export_model_fifs()` additionally writes each model as an ordinary `-ica.fif` that `mne.preprocessing.read_ica()` opens on a machine without jamica installed, so a decomposition never becomes readable only through this package.
- `AmicaICA` exposes a multi-model AMICA fit as one ordinary `mne.preprocessing.ICA` per model, so MNE's existing review tools work unchanged on each model while the mixture — the model priors and the posterior time course — stays on the parent. `apply()` raises for more than one model rather than silently reconstructing from the highest-weight one; name the model with `model_idx=` or use `models_[h].apply()`. Posteriors are reported on the input sampling grid for both Raw and Epochs, and `fit_sample_mask_` records which samples drove the fit. `fit_ica()` is unchanged.

### Bug Fixes

- Multi-model fits froze every model centre at zero whenever the caller had already centred the data, because the M-step gated its centre update on `do_mean` — which asks whether preprocessing removes the global mean, a separate question. The mixture could then only distinguish its models by their unmixing matrices. The centre update is now controlled by `AmicaConfig.update_c`, which defaults to following `do_mean` for a single model and to always updating for a mixture; single-model behaviour is unchanged.

### API Changes

- `jamica.amica` is now a stable, single-model solver boundary for ICA frameworks
  that already preprocess their data. With `whiten=False` it disables JAMICA
  centering, sphering, and PCA, composes any internal scalar rescaling into the
  returned unmixing matrix, and guarantees `Y == W @ X`. The function no longer
  accepts arbitrary configuration keywords, so callers cannot enable multiple
  models or hidden preprocessing through adapter parameters. It accepts both
  NumPy random-state APIs, reports attempted iterations accurately, and warns
  with `JamicaConvergenceWarning` when a finite last iterate has not converged.
  The top-level package now exposes `jamica.__version__` so optional-dependency
  version checks can enforce this contract.

### Documentation

- Added a project logo and rewrote the README opening around it. The README now
  leads with what jamica is and where the name comes from, and `docs/_static/`
  carries the generated logo, navbar mark and favicon. All of the assets are
  derived from a single master by `scripts/make_logo_assets.py`.
- Added an AI usage statement, and shortened the README's validation section to a
  summary plus a pointer at
  [jamica-benchmark](https://github.com/snesmaeili/jamica-benchmark), which holds
  the protocols, the cross-implementation comparisons and the manuscript figures.
  The patched Fortran reference is public there, which the README previously said
  it was not.
- Replaced the logo with the line-art mark and corrected how the assets are
  derived from it. The background removal kept anti-aliased edges opaque in
  their blended-with-white colour, which showed as a pale rim on any dark
  surface and became a bright halo in the dark variant; it now solves for
  coverage and colour separately. The dark variant also decided what counted
  as greyscale using HLS saturation, which is unstable for near-black pixels
  and left holes in the wordmark, and now uses absolute chroma.
- Restored the solid-fill logo artwork, and stopped downscaling the navbar mark
  to a fixed 512px. The mark is now capped rather than resized, so it keeps the
  master's native resolution when that is smaller than the cap instead of
  throwing away detail retina displays can show.
- The documentation build works again. `docs/contributing.md` includes `CONTRIBUTING.md`, so its document-relative link to `AI_USAGE.md` was resolved against `docs/` rather than the repository root and raised a warning, which the build treats as an error. The link is now absolute, which resolves for both GitHub and Sphinx.
- Trimmed the README's validation section to the result and a pointer. The scope
  detail and the instructions for reproducing the parity numbers now live in the
  documentation, under Numerical validation.
- `AmicaICA`, `read_amica_ica` and `get_model_ica` now appear in the API reference, and the introduction points multi-model users at `AmicaICA` rather than only at `fit_ica`.

## [0.2.0](https://github.com/snesmaeili/jamica/releases/tag/v0.2.0) (2026-08-13)

### Enhancements

- Bound the expectation step's temporaries by a block rather than by the recording. Those intermediates are `(n_comp, n_mix, n_samples)` tensors -- about eleven live at once, 8160 bytes per sample at 30 components and 3 mixtures -- so at full batch peak memory scaled with the recording. Blocking the time axis inside the compiled graph bounds them by the block instead, which cuts peak memory roughly fivefold and is also faster, because a block fits in cache where a whole recording never did. Measured across six EEG recordings, peak process memory falls 79% at every one of them (11.4--19.4 GiB to 2.4--4.1 GiB). ([#21](https://github.com/snesmaeili/jamica/pull/21))

### Bug Fixes

- `amica(X, whiten=True)` returned incorrect sources. With `whiten=True` the solver centres and spheres the data internally, so its unmixing matrix operates on whitened data, but the returned `Y` applied that matrix to the raw `X` — on a three-source mixture the sources correlated with ground truth at 0.67–0.75 instead of 1.00. `K` was also always `None`, so the sphering matrix could not be recovered to correct the result. `Y` is now computed as `W @ K @ (X - mean)` and `K` returns the sphering matrix. Only the `whiten=True` path was affected: MNE passes `whiten=False` on data it has pre-whitened itself, and `fit_ica` drives the solver directly with internal whitening disabled, so neither reached this. ([#20](https://github.com/snesmaeili/jamica/pull/20))
- Fixed a `NaN` in the generalized-Gaussian E-step when fitting with `dtype="float32"`. The small-value floor `jnp.maximum(|y|, 1e-300)` guarding `log|y|` used a literal that underflows to `0.0` in float32, so at an exact-zero source activation with `rho == 1` (the Laplacian endpoint) the shape term became `(rho-1)*log(0) = 0*-inf = NaN`, poisoning the sufficient statistics. The floor is now `jnp.finfo(dtype).tiny`, representable in both float32 and float64. Float64 results are unchanged (bit-identical), since the floor only differs for `|y| < 1e-300`, which no real fit reaches.

### API Changes

- `chunk_size` now defaults to `"auto"` rather than `None`. On a single-model CPU fit this blocks the expectation step at 4096 samples, which measures both smaller and faster than full batch at every problem size tested, so it is no longer something to opt into. Pass `chunk_size=None` to force the previous full-batch behaviour; regrouping the sums changes results by roughly 5e-10 relative per step, five orders inside the tolerance the full-batch and chunked paths are held to. ([#21](https://github.com/snesmaeili/jamica/pull/21))
- The distribution and import package are renamed from `amica` to `jamica`: install with `pip install jamica` and import with `from jamica import ...`. The old name installed a top-level `amica` module, which collided with `amica-python`, an independent implementation of the same algorithm by another author, so the two could not be present in one environment — the conda-forge packages had to be declared mutually exclusive. Under the new name they share no paths and can be installed together, which is what the benchmark suite comparing them needs. Exported names are unchanged: `amica`, `Amica`, `AmicaConfig`, `AmicaResult`, `fit_ica` and the rest keep their spelling, and `ica.method` is still `"amica"`, so migration is a one-line change to the import statement. Releases up to 0.1.0 remain available on PyPI under the old name.

### Miscellaneous

- Removed redundant transcendental evaluations from the density and accumulator hot loops: `logsumexp` already forms an exponential that was then recomputed, and the per-mixture loop took three logarithms and three exponentials for two distinct values. Added profiling tools for where a fit's time (`jamica.benchmark.profile_cpu`), memory (`profile_memory`) and scaling (`profile_scaling`) go, and `scripts/regression_vs_ref.py`, which fits identical data under two checkouts and reports the matched unmixing correlation and log-likelihood against a chosen baseline commit. ([#21](https://github.com/snesmaeili/jamica/pull/21)) ## [0.1.0](https://github.com/snesmaeili/jamica/releases/tag/v0.1.0) (2026-08-06)

### Enhancements

- Multi-model fits no longer materialise the full `(n_models, n_components, n_samples)` source array when computing model posteriors or when likelihood-based sample rejection is enabled. Both paths now honour `chunk_size`, bounding peak memory on long recordings. Results are unchanged.

### API Changes

- `fit_ica` now validates `n_components` instead of silently reinterpreting it. Requesting more components than there are selected channels raises `ValueError` (matching `sklearn.decomposition.PCA` and `mne.preprocessing.ICA`, which previously differed from this function), and requesting more than the estimated numerical rank of the data also raises. With `n_components` unset the estimated rank is used and a `RuntimeWarning` reports the value chosen. Previously the default kept every channel: on average-referenced EEG the trailing PCA direction has near-zero variance, which made the unmixing matrix numerically singular, collapsed `mixing_matrix_`, and caused `ICA.apply()` to return near-zero data with no warning.

## [0.0.1](https://github.com/snesmaeili/jamica/releases/tag/v0.0.1) (2026-05-07)

### Enhancements

- Initial release of amica, a native Python reimplementation of AMICA with optional JAX acceleration and MNE-Python integration. ([#1](https://github.com/snesmaeili/jamica/pull/1))

### Authors

- @snesmaeili and @hamzaabdelhedi ([#1](https://github.com/snesmaeili/jamica/pull/1))
