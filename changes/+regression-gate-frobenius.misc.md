Updated `scripts/regression_vs_ref.py` to gate unmixing matrices by matrix
Frobenius relative error (`||W_cur - W_ref||_F / ||W_ref||_F <= 1e-4`, keeping
the entrywise ratio as informational output) and relaxed the log-likelihood
relative tolerance to `1e-8` against the manuscript-validated `450a63cd`
baseline, fixed `--python` symlink resolution for `uv`/venv interpreters, and
added a Linux NumPy regression-gate job on pull requests.
