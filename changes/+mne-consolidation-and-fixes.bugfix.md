Fixed `AmicaResult.to_mne()` corrupting `unmixing_matrix_` via an erroneous
column-norm division, and accounted for model center `c_` and `data_scale`.
Consolidated MNE `ICA` construction across `AmicaResult.to_mne()`, `fit_ica()`,
`get_model_ica()`, and `AmicaICA` into a shared internal builder. Folded
per-model centers `c_h` into `pca_mean_` in `fit_ica()` and `get_model_ica()`
without double-folding. Applied `reject` and `flat` to `mne.Epochs` inputs in
`fit_ica()` and `AmicaICA`, setting dropped epochs to `False` in
`fit_sample_mask_` and `NaN` in `model_posteriors_`. Accepted
`reject_by_annotation='omit'` and `None`, and raised a clear `ValueError` when
all samples or epochs are excluded. Matched channels by name in
`AmicaICA.get_model_probabilities()` so reordered or extra channels work and
missing channels raise `ValueError`. Fixed `AmicaICA.save()` failing under HDF5
when `random_state` is a NumPy `Generator` or `RandomState` by storing `None`
in the saved metadata.
