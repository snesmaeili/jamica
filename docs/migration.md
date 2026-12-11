# Upgrading to 0.4

jamica 0.4.0 removes some legacy options and changes two defaults of the
MNE-Python wrappers. Most code written for 0.3 runs unchanged. This page lists
what to check; the [changelog](https://github.com/snesmaeili/jamica/blob/main/CHANGELOG.md)
has the full list of changes.

## Results differ slightly from 0.3

Fits do not reproduce 0.3.0 results bit for bit. The solver schedule was
corrected (`newt_start` and `rejstart` now count iterations from 1, `numdecs`
accumulates across likelihood increases, likelihood decreases decay the learning
rate on the same iteration, and non-positive-definite Newton fallbacks cap the
learning rate at `lrate0`), and several E-step and preprocessing operations are
evaluated in a different order. On an 8-source synthetic test (20,000 samples,
300 iterations, NumPy backend, same seed) 0.4.0 recovered the same components as
0.3.0, with a relative difference of 4.5e-5 in the unmixing matrix. Expect
differences of this kind, which can grow during Newton steps, and a different
stopping iteration on some data.

## Removed options

| Removed in 0.4 | Use instead |
| --- | --- |
| Environment variable `AMICA_NO_JAX` | `JAMICA_NO_JAX=1` |
| Environment variable `AMICA_XLA_SCHED` | `JAMICA_XLA_SCHED=1` |
| `AmicaConfig(do_pca=...)`, which had no effect | Nothing; `pcakeep` and `mineig` control dimensionality reduction, as in 0.3 |
| `AmicaConfig(do_approx_sphere=...)` and `do_approx=` in `compute_sphering_matrix` / `preprocess_data` | `sphere_type="pca"` or `sphere_type="zca"` |
| Positional arguments after `cov` in `compute_sphering_matrix` and after `data` in `preprocess_data` | Keyword arguments (positional calls now raise `TypeError`) |
| `jamica.benchmark` profiling tools | The [jamica-benchmark](https://github.com/snesmaeili/jamica-benchmark) repository |
| `jamica.binary` (`BinaryAmica`) and the attribute `Amica.rng`, which had no effect | Nothing; pass the seed as `Amica(config, random_state=...)` |
| Internal helpers `jamica.backend.get_array_module`, `ensure_numpy`, `optional_jit`, `jamica.likelihood.compute_loglik_chunk`, `compute_multimodel_loglikelihood`, `jamica.updates.compute_natural_gradient` and `update_model_weights` | Nothing; they were unused |

## Changed defaults in the MNE-Python wrappers

- `fit_ica()` and `AmicaICA` fitted on Raw data now leave out spans annotated
  as bad, as `mne.preprocessing.ICA.fit()` does
  (`reject_by_annotation=True`). Pass `reject_by_annotation=False` for the
  0.3 behaviour. `reject_by_annotation` comes before `verbose` in both
  signatures: code that passed `verbose` as the last positional argument now
  sets `reject_by_annotation` instead, so pass `verbose=` by keyword.
- `decim` now keeps every `decim`-th sample (`data[..., ::decim]`), as
  `mne.preprocessing.ICA.fit()` does, instead of low-pass filtering with
  `scipy.signal.decimate`. `AmicaICA.fit_sample_mask_` marks only the samples
  that were kept.
- `AmicaResult.to_mne()` divided the unmixing matrix by its column norms in
  0.3, which made the exported `ICA` object wrong. Re-export fits that went
  through `to_mne()` with 0.3.

The `jamica.amica` function that MNE-Python calls for
`mne.preprocessing.ICA(method="jamica")` keeps the 0.3 signature and contract.

## Other behaviour changes

- On the JAX backend, iterations run in blocks inside one compiled loop. Within
  a block, `AmicaResult.iteration_times` and `elapsed_times` report averages;
  the first iteration, the start of Newton updates and rejection or checkpoint
  boundaries are still timed individually.
- With `sphere_type="pca"`, blocked covariance summation can flip the sign of
  an eigenvector, so a fit can return the same components in a different order
  and with different signs.

## New options

- `AmicaConfig(dtype="mixed")` evaluates the E-step in `float32` and keeps
  accumulation, parameter updates and convergence checks in `float64`. It
  usually stops earlier than `dtype="float64"` under the default stopping
  rules; see [Numerical precision](explanation.md#numerical-precision-dtype)
  and the [FAQ](faq.md).
- `AmicaConfig(estep="auto")` (the default) uses a fused Pallas/Triton kernel
  for eligible fits whose data are on an NVIDIA GPU, and the XLA E-step
  otherwise. `estep="fused"` and `estep="classic"` never use the kernel.
  The kernel needs a GPU of compute capability 8.0 (Ampere) or newer; on older
  GPUs pass `estep="fused"` (see the [FAQ](faq.md)).
- `chunk_size="auto"` (the default) chooses the E-step block size for the
  device that holds the data: cache-sized blocks on CPU, and blocks that fit in
  a quarter of the free memory on a GPU, up to 4 GiB. When JAX does not report
  the GPU's memory, the GPU block size comes from a quarter of the available
  system RAM instead; set an integer `chunk_size` if such blocks do not fit.
