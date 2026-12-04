Added opt-in mixed-precision mode (`AmicaConfig(dtype="mixed")`) that stores
whitened data and evaluates per-chunk E-step GGD terms in `float32` while
accumulating per-sample log-likelihoods, weighted data sums, cross-block
sufficient statistics, M-step updates, Newton steps, and convergence tracking
in `float64`. For `num_models > 1`, each model's `log |det(W)|` is added per
sample in `float32` (for per-sample model posteriors), whereas
`log |det(sphere)|` (and `log |det(W)|` for `num_models == 1`) is added once in
`float64`. Sample-rejection log-likelihood passes and post-fit multi-model
posteriors run in `float64` on `float32`-rounded data with chunks sized by the
`float32` memory estimate. For single-model mixed fits with `do_reject=True`
and no chunking, weighted data-sum accumulation is blocked internally to remove
a transient `float64` copy of the whitened data (overall fit peak memory is
unchanged, as E-step temporaries dominate the peak). Near convergence,
`float32` E-step noise can cause `"mixed"` fits to terminate via the `minlrate`
stop on some data (LL decreases halve the learning-rate ceiling every
`max_decs` decreases until `lrate <= minlrate`; 82 decreases under defaults)
rather than through `min_dll`. On `ds004505` sub-01 (1,000 iterations), full
`float32` precision (CPU job 8260983; GPU job 8348495 with
`jax_default_matmul_precision="highest"`) ran all 1,000 iterations with 8-9 LL
decreases, matching `float64` (8 decreases), whereas GPU TF32 (job 8348495)
stopped at 410-433 iterations with final LL about `6e-3` below `float64`. On a
toy `6 x 5,000` dataset (job 8348495), full `float32` precision still stopped
via `minlrate` after 82 LL decreases at 903-939 iterations, while GPU TF32
stopped at 293-1,015 iterations with final LL `0.0009`-`0.0011` lower across
all 4 cases. TF32 on GPU made the `minlrate` stop much earlier and lowered the
final LL; this release removes the TF32 effect by requesting
`jax.lax.Precision.HIGHEST` on mixed-mode GPU E-step matrix multiplications.
The default `dtype="float64"` is unchanged.
