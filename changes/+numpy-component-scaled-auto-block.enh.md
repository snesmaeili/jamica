Scaled the `chunk_size="auto"` E-step target block on the NumPy fallback
(`not HAS_JAX`) by component count `C` via
`B = clamp(largest power of 2 <= 32768 // C, 1024, 4096)` (`C <= 8 -> 4096`,
`9 <= C <= 16 -> 2048`, `C >= 17 -> 1024`), so `C * B` bounds the unfused
`(10K + 3) * C * B` NumPy E-step workspace while keeping enough work per NumPy
call at low component counts. JAX CPU auto-blocking (`_CPU_TARGET_BLOCK = 4096`)
and explicit integer `chunk_size` overrides are unchanged.
