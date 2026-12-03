Extended the register-resident Pallas/Triton GPU generalized-Gaussian E-step to
multi-model fits (`num_models > 1`). Under `AmicaConfig(estep="auto")` on GPU
(when Triton is available, `1 <= num_mix_comps <= 8`, and chunk length >= 256),
multi-model fits now evaluate per-model source log-likelihoods and posterior-weighted
sufficient statistics in registers via a two-pass kernel without materializing
`(num_models, n_components, num_mix_comps, n_samples)` intermediates in device
memory. `estep="fused"`, `estep="classic"`, CPU, and NumPy fits continue to use
the existing XLA/NumPy multi-model paths unchanged.
