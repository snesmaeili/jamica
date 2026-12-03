Batched EM iterations inside `jax.lax.scan` blocks on the JAX fused single-model
and multi-model solver paths, reducing Python host dispatch and synchronization
overhead while preserving bit-for-bit numerical equivalence across phase
transitions, sample rejection, mid-block convergence, NaN/Inf recovery, and
checkpoint boundaries. Added an optional GPU-only register-resident
Pallas/Triton generalized-Gaussian E-step kernel (`jamica._pallas_ggd`) that
tiles across samples in registers without materializing `(n_comp, n_mix, n_samples)`
intermediates or per-component log-likelihood arrays in device memory, with
lazy feature detection and zero new dependencies; CPU and NumPy fits remain
unchanged.
