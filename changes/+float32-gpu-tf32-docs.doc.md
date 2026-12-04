Document that `AmicaConfig(dtype="float32")` uses JAX's default TF32 (10-bit
mantissa) matrix multiplication on NVIDIA Ampere/Hopper and newer GPUs—unlike
`dtype="mixed"`, which requests full IEEE `float32` precision
(`jax.lax.Precision.HIGHEST`) on E-step matrix multiplications—along with the
measured convergence impact on `ds004505`, guidance to prefer `"mixed"` for
GPU accuracy, and the behavior and remaining `float32` accumulation limits of
`jax_default_matmul_precision="highest"` /
`JAX_DEFAULT_MATMUL_PRECISION=highest`.
