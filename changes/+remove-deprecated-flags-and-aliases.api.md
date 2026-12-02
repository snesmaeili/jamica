Removed unused configuration flags and legacy environment variable aliases, and
made optional preprocessing arguments keyword-only:

- Removed `AMICA_NO_JAX` and `AMICA_XLA_SCHED`; use `JAMICA_NO_JAX` and
  `JAMICA_XLA_SCHED` instead.
- Removed unused `AmicaConfig.do_pca`; control dimensionality reduction with
  `AmicaConfig.pcakeep` and `AmicaConfig.mineig`.
- Removed unused `AmicaConfig.do_approx_sphere` and the `do_approx` parameter
  on `compute_sphering_matrix` / `preprocess_data`; select whitening mode via
  `sphere_type` (`"pca"` or `"zca"`).
- Made all parameters after `cov` in `compute_sphering_matrix` and after `data`
  in `preprocess_data` keyword-only so stale positional calls raise `TypeError`.
