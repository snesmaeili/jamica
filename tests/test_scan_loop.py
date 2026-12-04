"""Tests for the batched jax.lax.scan EM iteration loop in jamica.solver."""

from __future__ import annotations

import os

import numpy as np
import pytest

import jamica.solver as solver
from jamica import Amica, AmicaConfig
from jamica.backend import HAS_JAX, jax

requires_jax = pytest.mark.skipif(not HAS_JAX, reason="batched lax.scan loop requires JAX")


def _gpu_nondeterministic_xla() -> bool:
    """Return True on JAX GPU when deterministic XLA ops are not enabled."""
    if not HAS_JAX or jax.default_backend() == "cpu":
        return False
    return "--xla_gpu_deterministic_ops=true" not in os.environ.get("XLA_FLAGS", "")


def _assert_bit_exact_results(res_scan, res_single):
    for attr in (
        "unmixing_matrix_white_",
        "mixing_matrix_white_",
        "alpha_",
        "mu_",
        "sbeta_",
        "rho_",
        "c_",
        "gm_",
        "log_likelihood",
    ):
        a = np.asarray(getattr(res_scan, attr))
        b = np.asarray(getattr(res_single, attr))
        assert np.array_equal(a, b), (
            f"{attr} diverged: max_diff={float(np.max(np.abs(a - b))) if a.size else 0.0}"
        )
    if res_single.model_posteriors_ is not None:
        a = np.asarray(res_scan.model_posteriors_)
        b = np.asarray(res_single.model_posteriors_)
        max_diff = float(np.max(np.abs(a - b))) if a.size else 0.0
        assert np.array_equal(a, b), f"model_posteriors_ diverged: max_diff={max_diff}"
    else:
        assert res_scan.model_posteriors_ is None
    assert res_scan.n_iter == res_single.n_iter
    assert res_scan.converged == res_single.converged
    assert res_scan.n_rejected_ == res_single.n_rejected_
    if res_single.sample_mask_ is not None:
        assert np.array_equal(res_scan.sample_mask_, res_single.sample_mask_)
    else:
        assert res_scan.sample_mask_ is None


def _assert_multimodel_scan_parity(res_scan, res_single, *, dtype: str):
    """Assert bit-exact parity on CPU/deterministic GPU, or calibrated tolerance on GPU."""
    if not _gpu_nondeterministic_xla():
        _assert_bit_exact_results(res_scan, res_single)
        return

    # On GPU without --xla_gpu_deterministic_ops=true, XLA parallel reductions
    # can associate in different floating-point orders between the scanned and
    # single-step compiled graphs. In multi-model fits, a 1-ULP difference in
    # rho_numer amplifies across 21+ Newton steps (e.g. ~2e-4 on W and ~4e-6 on
    # LL). Low-weight flat-tailed outlier-catcher components (alpha < 0.1, e.g.
    # alpha=0.066, sbeta=0.21, rho=1.0 on Student-t sources) are nearly flat in
    # likelihood so their mu can shift by ~0.5 with <3e-6 LL change; compare
    # mu/sbeta/rho tightly on well-supported components (alpha >= 0.1) and check
    # finiteness across all components.
    param_tol = 1e-2 if dtype == "mixed" else 5e-3
    ll_tol = 2e-4 if dtype == "mixed" else 5e-5
    for attr in (
        "unmixing_matrix_white_",
        "mixing_matrix_white_",
        "alpha_",
        "c_",
        "gm_",
    ):
        np.testing.assert_allclose(
            np.asarray(getattr(res_scan, attr)),
            np.asarray(getattr(res_single, attr)),
            rtol=param_tol,
            atol=param_tol,
            err_msg=(
                f"{attr} diverged beyond GPU non-deterministic parallel reduction "
                f"tolerance ({dtype})"
            ),
        )
    active = np.asarray(res_single.alpha_) >= 0.1
    assert np.any(active), "expected well-supported mixture components"
    for attr in ("mu_", "sbeta_", "rho_"):
        got = np.asarray(getattr(res_scan, attr))
        want = np.asarray(getattr(res_single, attr))
        assert np.all(np.isfinite(got)) and np.all(np.isfinite(want)), (
            f"{attr} has non-finite entry"
        )
        np.testing.assert_allclose(
            got[active],
            want[active],
            rtol=param_tol,
            atol=param_tol,
            err_msg=(
                f"{attr} (alpha >= 0.1) diverged beyond GPU non-deterministic parallel "
                f"reduction tolerance ({dtype})"
            ),
        )
    if res_single.model_posteriors_ is not None:
        np.testing.assert_allclose(
            np.asarray(res_scan.model_posteriors_),
            np.asarray(res_single.model_posteriors_),
            rtol=param_tol,
            atol=param_tol,
            err_msg=(
                "model_posteriors_ diverged beyond GPU non-deterministic parallel "
                f"reduction tolerance ({dtype})"
            ),
        )
    else:
        assert res_scan.model_posteriors_ is None
    np.testing.assert_allclose(
        np.asarray(res_scan.log_likelihood),
        np.asarray(res_single.log_likelihood),
        rtol=ll_tol,
        atol=ll_tol,
        err_msg=(
            "log_likelihood diverged beyond GPU non-deterministic parallel "
            f"reduction tolerance ({dtype})"
        ),
    )
    assert res_scan.n_iter == res_single.n_iter
    assert res_scan.converged == res_single.converged
    assert res_scan.n_rejected_ == res_single.n_rejected_
    if res_single.sample_mask_ is not None:
        assert np.array_equal(res_scan.sample_mask_, res_single.sample_mask_)
    else:
        assert res_scan.sample_mask_ is None


@requires_jax
@pytest.mark.parametrize(
    ("dtype", "chunk_size"),
    [
        ("float64", None),
        ("float64", 400),
        ("mixed", None),
        ("mixed", 400),
        ("float32", 400),
    ],
)
def test_scan_single_model_bit_exact_parity(monkeypatch, make_mixed_sources, dtype, chunk_size):
    """Single-model batched scan matches single-step execution bit-for-bit."""
    X = make_mixed_sources(n_comp=4, n_samples=1000, seed=11)
    cfg = AmicaConfig(
        max_iter=35,
        dtype=dtype,
        chunk_size=chunk_size,
        newt_start=15,
        use_min_dll=False,
        use_grad_norm=False,
    )
    res_scan = Amica(cfg, random_state=0).fit(X)
    # _SCAN_BLOCK_STEPS is the only switch to force the single-step reference path.
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)
    _assert_bit_exact_results(res_scan, res_single)


@requires_jax
@pytest.mark.parametrize(
    ("dtype", "chunk_size"),
    [
        ("float64", None),
        ("float64", 400),
        ("mixed", 400),
    ],
)
def test_scan_multimodel_bit_exact_parity(monkeypatch, make_mixed_sources, dtype, chunk_size):
    """Multi-model batched scan matches single-step execution bit-for-bit on CPU.

    On CPU and on GPU with ``XLA_FLAGS="--xla_gpu_deterministic_ops=true"``,
    batched ``lax.scan`` and single-step execution agree bit-for-bit. On GPU
    without ``--xla_gpu_deterministic_ops=true``, XLA parallel reductions can
    associate in different floating-point orders across the two compiled
    graphs, so a 1-ULP difference in ``rho_numer`` can amplify across 35
    multi-model Newton steps; GPU without deterministic ops checks explicit
    parameter and log-likelihood tolerances while keeping ``n_iter`` and
    ``n_rejected_`` exact.
    """
    X = make_mixed_sources(n_comp=4, n_samples=1000, seed=19)
    cfg = AmicaConfig(
        num_models=3,
        max_iter=35,
        dtype=dtype,
        chunk_size=chunk_size,
        newt_start=15,
        use_min_dll=False,
        use_grad_norm=False,
    )
    res_scan = Amica(cfg, random_state=0).fit(X)
    # _SCAN_BLOCK_STEPS is the only switch to force the single-step reference path.
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)
    _assert_multimodel_scan_parity(res_scan, res_single, dtype=dtype)


@requires_jax
@pytest.mark.parametrize("num_models", [1, 3])
def test_scan_sample_rejection_bit_exact_parity(monkeypatch, make_mixed_sources, num_models):
    """Likelihood-based sample rejection fires on the exact same iterations under scan.

    On CPU and on GPU with ``XLA_FLAGS="--xla_gpu_deterministic_ops=true"``,
    both ``num_models=1`` and ``num_models=3`` agree bit-for-bit. On GPU
    without ``--xla_gpu_deterministic_ops=true``, XLA parallel reductions can
    associate in different floating-point orders for multi-model fits, so
    ``num_models > 1`` uses the calibrated GPU tolerance while keeping
    ``n_iter`` and ``n_rejected_`` exact.
    """
    X = make_mixed_sources(n_comp=4, n_samples=1000, seed=23)
    cfg = AmicaConfig(
        num_models=num_models,
        max_iter=40,
        dtype="float64",
        chunk_size=400,
        newt_start=20,
        do_reject=True,
        rejstart=12,
        rejint=12,
        numrej=2,
        use_min_dll=False,
        use_grad_norm=False,
    )
    res_scan = Amica(cfg, random_state=0).fit(X)
    # _SCAN_BLOCK_STEPS is the only switch to force the single-step reference path.
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)
    assert res_scan.n_rejected_ > 0
    if num_models > 1:
        _assert_multimodel_scan_parity(res_scan, res_single, dtype="float64")
    else:
        _assert_bit_exact_results(res_scan, res_single)


@requires_jax
def test_scan_mid_block_convergence_bit_exact_parity(monkeypatch, make_mixed_sources):
    """Convergence inside a scan block halts cleanly with bit-exact state and LL."""
    X = make_mixed_sources(n_comp=4, n_samples=1000, seed=29)
    cfg = AmicaConfig(
        max_iter=100,
        dtype="float64",
        chunk_size=400,
        newt_start=15,
        use_min_dll=True,
        min_dll=1e-2,
        max_incs=2,
        use_grad_norm=False,
    )
    res_scan = Amica(cfg, random_state=0).fit(X)
    # _SCAN_BLOCK_STEPS is the only switch to force the single-step reference path.
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)
    assert res_scan.converged is True
    assert res_scan.n_iter < solver._SCAN_BLOCK_STEPS or res_scan.n_iter % 10 != 0
    _assert_bit_exact_results(res_scan, res_single)


@requires_jax
def test_scan_checkpoint_bit_exact_parity(monkeypatch, make_mixed_sources, tmp_path):
    """Checkpoint files written at writestep boundaries match single-step execution."""
    X = make_mixed_sources(n_comp=4, n_samples=800, seed=31)
    dir_scan = tmp_path / "scan"
    dir_single = tmp_path / "single"
    cfg_scan = AmicaConfig(
        max_iter=35,
        dtype="float64",
        chunk_size=400,
        newt_start=20,
        writestep=15,
        outdir=dir_scan,
        use_min_dll=False,
        use_grad_norm=False,
    )
    cfg_single = AmicaConfig(
        max_iter=35,
        dtype="float64",
        chunk_size=400,
        newt_start=20,
        writestep=15,
        outdir=dir_single,
        use_min_dll=False,
        use_grad_norm=False,
    )

    Amica(cfg_scan, random_state=0).fit(X)
    # _SCAN_BLOCK_STEPS is the only switch to force the single-step reference path.
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    Amica(cfg_single, random_state=0).fit(X)

    loaded_scan = Amica.load(dir_scan).result_
    loaded_single = Amica.load(dir_single).result_
    assert loaded_scan is not None and loaded_single is not None
    assert loaded_scan.n_iter == 30
    _assert_bit_exact_results(loaded_scan, loaded_single)


@requires_jax
def test_scan_nan_recovery_bit_exact_parity(monkeypatch):
    """Guarded NaN/Inf steps inside a scan block halve lrate and match single-step exactly."""
    rng = np.random.default_rng(123)
    X = rng.laplace(size=(4, 600))
    cfg = AmicaConfig(
        max_iter=25,
        lrate=1e20,
        minlrate=1e-30,
        dtype="float32",
        doscaling=False,
        chunk_size=300,
        newt_start=50,
        use_min_dll=False,
        use_grad_norm=False,
    )
    res_scan = Amica(cfg, random_state=0).fit(X)
    # _SCAN_BLOCK_STEPS is the only switch to force the single-step reference path.
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)
    assert 0 < len(res_scan.log_likelihood) < res_scan.n_iter
    assert np.all(np.isfinite(res_scan.unmixing_matrix_white_))
    _assert_bit_exact_results(res_scan, res_single)


@requires_jax
def test_scan_timing_invariants(make_mixed_sources):
    """Scanned fits populate positive iteration_times and non-decreasing elapsed_times."""
    X = make_mixed_sources(n_comp=4, n_samples=800, seed=37)
    cfg = AmicaConfig(
        max_iter=35,
        dtype="float64",
        chunk_size=400,
        newt_start=15,
        use_min_dll=False,
        use_grad_norm=False,
    )
    res = Amica(cfg, random_state=0).fit(X)
    assert len(res.iteration_times) == res.n_iter == 35
    assert len(res.elapsed_times) == res.n_iter == 35
    assert np.all(res.iteration_times > 0.0)
    assert np.all(np.diff(res.elapsed_times) >= 0.0)


@requires_jax
def test_scan_newton_fallback_bit_exact_parity(monkeypatch):
    """Newton natural-gradient fallback inside a scan block matches single-step bit-for-bit."""
    rng = np.random.default_rng(5)
    # Near-Gaussian data with newt_start=1 triggers non-PD Hessian fallbacks inside scan blocks.
    X = rng.standard_normal((4, 800))
    cfg = AmicaConfig(
        max_iter=20,
        dtype="float64",
        chunk_size=400,
        newt_start=1,
        rho0=2.0,
        update_rho=False,
        use_min_dll=False,
        use_grad_norm=False,
    )
    res_scan = Amica(cfg, random_state=0).fit(X)
    # _SCAN_BLOCK_STEPS is the only switch to force the single-step reference path.
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)
    _assert_bit_exact_results(res_scan, res_single)


@requires_jax
@pytest.mark.parametrize("num_models", [1, 2])
def test_scan_newton_transition_single_trace(monkeypatch, make_mixed_sources, num_models):
    """Crossing newt_start with do_newton=True traces/compiles the scan graph only once."""
    X = make_mixed_sources(n_comp=4, n_samples=800, seed=41)
    body_name = "_amica_step_fused_body" if num_models == 1 else "_amica_step_multimodel_body"
    orig_body = getattr(solver, body_name)
    trace_calls = []

    def _counting_body(*args, **kwargs):
        trace_calls.append(kwargs.get("compute_newton"))
        return orig_body(*args, **kwargs)

    monkeypatch.setattr(solver, body_name, _counting_body)
    cfg = AmicaConfig(
        num_models=num_models,
        max_iter=25,
        dtype="float64",
        chunk_size=400,
        do_newton=True,
        newt_start=12,
        use_min_dll=False,
        use_grad_norm=False,
    )
    jax.clear_caches()
    try:
        res_scan = Amica(cfg, random_state=0).fit(X)
    finally:
        jax.clear_caches()

    # Exactly one trace across the entire fit (iterations 0..10 pre-Newton and 11..24 Newton).
    assert trace_calls == [True], f"expected 1 trace with compute_newton=True, got {trace_calls}"

    # Verify do_newton=False still skips Newton accumulators statically.
    trace_calls.clear()
    cfg_no_newt = AmicaConfig(
        num_models=num_models,
        max_iter=15,
        dtype="float64",
        chunk_size=400,
        do_newton=False,
        use_min_dll=False,
        use_grad_norm=False,
    )
    jax.clear_caches()
    try:
        Amica(cfg_no_newt, random_state=0).fit(X)
    finally:
        jax.clear_caches()
    assert trace_calls == [False], f"expected 1 trace with compute_newton=False, got {trace_calls}"

    # Verify exact numerical parity across newt_start against single-step execution.
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)
    if num_models > 1:
        _assert_multimodel_scan_parity(res_scan, res_single, dtype="float64")
    else:
        _assert_bit_exact_results(res_scan, res_single)
