Batched EM iterations inside `jax.lax.scan` blocks on the JAX fused single-model
and multi-model solver paths, reducing Python host dispatch and synchronization
overhead while preserving bit-for-bit numerical equivalence on CPU across phase
transitions, sample rejection, mid-block convergence, NaN/Inf recovery, and
checkpoint boundaries. With scan batching active, `AmicaResult.iteration_times`
and `AmicaResult.elapsed_times` report per-block averages (and linearly
interpolated cumulative times) within multi-step blocks, while iteration 0,
Newton-phase entry, the first masked iteration after sample rejection, and
rejection/checkpoint boundaries remain single-iteration measurements. Added a
register-resident Pallas/Triton GPU generalized-Gaussian E-step kernel for
single-model fits only, tiling samples in registers without materializing
`(n_comp, n_mix, n_samples)` intermediates or per-component log-likelihood
arrays in device memory (with lazy feature detection and zero new
dependencies). GPU execution is controlled through `AmicaConfig.estep`: `"auto"`
(default) uses the GPU kernel for eligible single-model fits whose data reside
on a GPU and the XLA fused E-step otherwise (CPU, NumPy, and multi-model fits);
`"fused"` always uses the XLA fused E-step and never dispatches to the GPU
kernel (identical to `"auto"` on CPU and NumPy); and `"classic"` keeps the
reference eager/classic path and never uses the GPU kernel. Calling `Amica.fit`
on a single-device JAX array now runs on that array's device. `chunk_size="auto"`
now follows `jax.default_device` when one is set. CPU results remain
bit-identical to `main`. On GPU, both `estep="fused"` (scan loop only) and
`estep="auto"` (scan loop + kernel) differ from `main` at rounding level: in
H100 validation (job 8269275, CUDA 12.9, `ptxas` 12.9.86), `float64` fits
differ at rounding level (first 10 iterations `|dLL| <= 8.2e-15`, final
`|dLL| <= 3.7e-6` across 10 fixed-iteration configurations; `early_stop_float64`
stopped at 1,082 iterations with `estep="fused"` (`dLL = +5.41e-6`) and 1,063
with `estep="auto"` (`dLL = +2.36e-6`) vs 1,062 on `main`, compared with 1,070
for a 1-ULP input shift of `main`), while `mixed` fits can stop at a different
iteration under default stopping (`early_stop_mixed` stopped at 931 iterations
with `estep="fused"` (`dLL = -2.05e-5`) and 263 with `estep="auto"`
(`dLL = -1.91e-4`) vs 824 on `main`, within the 295–1,015 bimodal stopping
range observed on `main` itself under three `±2^-24` input shifts, and 263–1,007
for `estep="auto"` across unshifted and those same shifts).
