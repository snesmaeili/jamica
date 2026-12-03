Request `jax.lax.Precision.HIGHEST` on `float32` E-step matrix multiplications
(both single-model and multi-model accumulators) so GPUs that default to 10-bit
TF32 preserve full 24-bit IEEE `float32` precision in `dtype="mixed"` and
`dtype="float32"` fits, preventing premature convergence from TF32 truncation
noise.
