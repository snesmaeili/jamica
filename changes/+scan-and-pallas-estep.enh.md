Batched EM iterations inside `jax.lax.scan` blocks on the JAX fused single-model
and multi-model solver paths, reducing Python host dispatch and synchronization
overhead while remaining bit-identical on CPU to the previous single-step loop
across phase transitions, sample rejection, mid-block convergence, NaN/Inf
recovery, and checkpoint boundaries. With scan batching active,
`AmicaResult.iteration_times` and `AmicaResult.elapsed_times` report per-block
averages (and linearly interpolated cumulative times) within multi-step blocks,
while iteration 0, Newton-phase entry, the first masked iteration after sample
rejection, and rejection/checkpoint boundaries remain single-iteration
measurements. Added a register-resident Pallas/Triton GPU generalized-Gaussian
E-step kernel for single-model fits only, tiling samples in registers without
materializing `(n_comp, n_mix, n_samples)` intermediates or per-component
log-likelihood arrays in device memory (with lazy feature detection and zero new
dependencies). GPU execution is controlled through `AmicaConfig.estep`: `"auto"`
(default) uses the GPU kernel for eligible single-model fits whose data reside
on a GPU and the XLA fused E-step otherwise (CPU, NumPy, and multi-model fits);
`"fused"` always uses the XLA fused E-step and never dispatches to the GPU
kernel (identical to `"auto"` on CPU and NumPy); and `"classic"` keeps the
reference eager/classic path and never uses the GPU kernel. Calling `Amica.fit`
on a single-device JAX array now runs on that array's device.
`chunk_size="auto"` now follows `jax.default_device` when one is set. Results
remain bit-identical on CPU to the previous single-step loop. On GPU, results
from both `estep="fused"` (scan loop only) and `estep="auto"` (scan loop + GPU
kernel) differ at rounding level from the previous single-step loop, so the
stopping iteration can change; mixed-precision fits on GPU can also stop at a
different iteration, and a separate change will address the cause.
