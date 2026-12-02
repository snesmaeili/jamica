Single-model and multi-model E-steps now share a vectorized generalized-Gaussian
kernel in `jamica._ggd` that removes nested `vmap` loops and eliminates
redundant `log`/`exp` passes via algebraic identities. Fixed-shape fits with
`update_rho=False` and `rho=1.0` or `rho=2.0` now specialize without evaluating
`log` or `exp` for `|y|^rho`. Multi-model fits now use a single compiled graph
with in-graph `fori_loop` time blocking on CPU, matching the single-model path.
Fit results are identical to the previous release up to rounding; differences
can grow during Newton steps.
