Added opt-in mixed-precision mode (`AmicaConfig(dtype="mixed")`) that stores
whitened data and evaluates per-chunk E-step GGD terms in `float32` while
accumulating cross-block sufficient statistics, log-determinant offsets, M-step
updates, Newton steps, and convergence tracking in `float64`. The default
`dtype="float64"` is unchanged; `dtype="mixed"` lowers E-step memory footprint
and speeds up E-step evaluation at the cost of `float32` E-step rounding while
retaining `float64` accumulation and parameter state.
