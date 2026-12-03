Batched EM iterations inside `jax.lax.scan` blocks on the JAX fused single-model
and multi-model solver paths, reducing Python host dispatch and synchronization
overhead while preserving bit-for-bit numerical equivalence on CPU across phase
transitions, sample rejection, mid-block convergence, NaN/Inf recovery, and
checkpoint boundaries. With scan batching active, `AmicaResult.iteration_times`
and `AmicaResult.elapsed_times` report per-block averages (and linearly
interpolated cumulative times) within multi-step blocks, while iteration 0,
Newton-phase entry, and rejection/checkpoint boundaries remain single-iteration
measurements. Added an automatic GPU-only register-resident Pallas/Triton
generalized-Gaussian E-step kernel (`jamica._pallas_ggd`) that tiles across
samples in registers without materializing `(n_comp, n_mix, n_samples)`
intermediates or per-component log-likelihood arrays in device memory, with
lazy feature detection and zero new dependencies; CPU and NumPy fits do not
dispatch to the Pallas kernel and remain numerically unchanged.
