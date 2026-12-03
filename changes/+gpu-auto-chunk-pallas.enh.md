Updated `chunk_size="auto"` VRAM estimation on GPU to account for the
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
