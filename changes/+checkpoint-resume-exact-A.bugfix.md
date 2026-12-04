`Amica.fit(..., init_params=...)` now accepts an optional `"A"` (whitened mixing
matrix) together with `init_weights`. Resuming from a saved fit with both
restores the exact model state, so a 50 + 50 iteration resume reproduces a
single 100-iteration fit exactly. Without `"A"`, `A` is still rebuilt as
`pinv(W)`, whose rounding error can grow over later iterations.
