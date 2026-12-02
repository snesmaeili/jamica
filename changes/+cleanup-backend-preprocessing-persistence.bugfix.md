Cleaned up unreachable accumulator paths, removed deprecated flags and aliases,
guarded import-time backend side effects, and fixed physical-scale
preprocessing, persistence, metrics, and visualization bugs. Removed unused
`mu_denom_gt2` / `beta_denom_gt2` accumulators and `rho > 2` branches
(unreachable under `maxrho <= 2.0`), dropped unused `AmicaConfig.do_pca`,
`AmicaConfig.do_approx_sphere`, and `preprocessing.do_approx`, replaced
`AMICA_NO_JAX` / `AMICA_XLA_SCHED` with `JAMICA_NO_JAX` / `JAMICA_XLA_SCHED`,
added `JAMICA_NO_XLA_FLAGS` / `JAMICA_NO_CACHE` guards while respecting an
explicit `JAX_ENABLE_X64=0` (and raising `RuntimeError` in `Amica.fit` if
`dtype="float64"` is requested when x64 is disabled), made `mineig` scale-aware
so Volt EEG and Tesla MEG data whiten without false flat-channel errors, fixed
`Amica.transform` / `inverse_transform` for nonzero `c_` and multi-model fits,
fixed `Amica.save` / `load` to match Fortran `amica17` column-major
model-slowest layout (including whitened-space `A`, full `(n_channels, n_channels)` `S` with PCA reduction, `data_scale != 1`, and `num_models > 1`),
fixed `source_kurtosis` (`axis=-1`) and multi-model / `data_scale` handling in
`jamica.viz`, repaired malformed docstrings in `jamica.likelihood` and
`jamica.config`, and consolidated `peak_rss_gib()` in
`jamica.benchmark._measure` using `ru_maxrss` first on POSIX.
