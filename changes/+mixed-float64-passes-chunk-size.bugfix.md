Sized all auxiliary XLA passes under `chunk_size="auto"` — single-model and
multi-model sample-rejection log-likelihood passes and post-fit multi-model
posteriors — using the XLA memory estimate in state dtype whenever either their
path (XLA vs. GPU kernel) or their dtype (`float64` vs. `float32` in
`dtype="mixed"`) differs from what sized the E-step. Previously, non-kernel
`dtype="mixed"` fits and multi-model `dtype="mixed"` fits reused the `float32`
E-step chunk size for these `float64` passes, roughly doubling their peak
temporary allocation relative to the memory budget. Explicit integer and `None`
`chunk_size` values continue to be forwarded unchanged.
