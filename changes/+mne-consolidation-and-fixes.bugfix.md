Consolidated MNE `ICA` construction across `AmicaResult.to_mne()`, `fit_ica()`,
`get_model_ica()`, and `AmicaICA` into a shared internal builder and fixed MNE
integration bugs: removed the erroneous column-norm scaling in
`AmicaResult.to_mne()` and added `model_idx`, model-center `c_`, and
`data_scale` support; folded model centers `c_h` into `pca_mean_` in `fit_ica()`
and `get_model_ica()`; added support for `float` `n_components` in `(0, 1)`,
channel-name and boolean-mask `picks`, `reject`/`flat` on `mne.Epochs` (with 2D
masks and `NaN` posteriors on dropped epochs), and
`reject_by_annotation='omit'`/`None`; matched channels by name and added chunked
posterior evaluation in `AmicaICA.get_model_probabilities()`; and fixed
`AmicaICA.save()` when `random_state` is a NumPy `Generator` or `RandomState`.
