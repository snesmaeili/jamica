Switched `decim` in `fit_ica()` and `AmicaICA` from `scipy.signal.decimate` FIR
filtering to MNE-style strided slicing (`::decim`), matching
`mne.preprocessing.ICA.fit()` and avoiding FIR ringing across epoch or
`BAD`-annotation boundaries. `AmicaICA.fit_sample_mask_` now marks only the
retained strided samples `True` (so `fit_sample_mask_.sum()` matches the number
of samples passed to AMICA), while `AmicaICA.model_posteriors_` remains finite
across all non-rejected grid points.
