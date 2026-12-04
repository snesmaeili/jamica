Skipped multi-model scan bit-exact parity tests in `tests/test_scan_loop.py`
on GPU unless `XLA_FLAGS="--xla_gpu_deterministic_ops=true"` is set, replacing
the flaky non-deterministic tolerance fallback in `_assert_multimodel_scan_parity`
so bit-exact parity is asserted on CPU and deterministic GPU runs without
spurious failures from non-deterministic GPU parallel reductions.
