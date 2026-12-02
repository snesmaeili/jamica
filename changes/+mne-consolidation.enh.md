`fit_ica()` and `AmicaICA` now accept a `float` `n_components` in `(0, 1)` to
select PCA components by cumulative explained variance. `fit_ica()` and
`AmicaICA` now accept channel-name lists, channel-type lists, and boolean masks
in `picks`. `fit_ica()` and `AmicaICA` now also accept
`reject_by_annotation='omit'` and `None`. `AmicaICA.get_model_probabilities()`
now accepts an optional `chunk_size` keyword argument and defaults to
memory-bounded chunked evaluation. `AmicaResult.to_mne()` now accepts
`model_idx` to export any model from a multi-model fit.
