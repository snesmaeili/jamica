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
unchanged, as E-step temporaries dominate the peak). Near convergence, iteration-to-iteration `|dLL|` in
`"mixed"` mode has a `float32` noise floor of roughly `1e-8` (vs `~5e-10` in
`"float64"`). With the default `min_dll=1e-9`, `"mixed"` fits therefore
typically terminate via the `minlrate` stop (driven by `float32`-noise LL
decreases halving the learning-rate ceiling until `lrate <= minlrate`; 82
decreases under defaults) rather than through `min_dll`. The default
`dtype="float64"` is unchanged.
