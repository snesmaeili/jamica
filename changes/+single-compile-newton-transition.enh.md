Eliminated the second XLA compilation at `newt_start` on JAX fits with
`do_newton=True` by passing static `compute_newton=do_newton` across the whole
fit and letting the M-step's existing `lax.cond` switch on `iteration >= newt_start` inside a single compiled scan graph (while still skipping Newton
accumulators statically when `do_newton=False`, and skipping them per-iteration
on the eager NumPy fallback). This cuts large XLA compilations from 2 to 1,
reduces peak RSS and total fit time, and keeps results bit-for-bit identical.
