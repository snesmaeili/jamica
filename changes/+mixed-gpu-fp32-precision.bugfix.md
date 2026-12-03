Request `jax.lax.Precision.HIGHEST` on GPU `float32` E-step matrix
multiplications (both single-model and multi-model accumulators) in
`dtype="mixed"` mode so GPUs that default to 10-bit TF32 preserve full 24-bit
IEEE `float32` precision, preventing premature `minlrate` termination and lower
final log-likelihood from TF32 truncation noise.
