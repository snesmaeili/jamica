"""Tests for the batched jax.lax.scan EM iteration loop in jamica.solver."""

from __future__ import annotations

import numpy as np
import pytest

import jamica.solver as solver
from jamica import Amica, AmicaConfig
from jamica.backend import HAS_JAX

requires_jax = pytest.mark.skipif(not HAS_JAX, reason="batched lax.scan loop requires JAX")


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
        max_diff = float(np.max(np.abs(a - b))) if a.size else 0.0
        assert max_diff == 0.0, f"{attr} diverged: max_diff={max_diff}"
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
    """Multi-model batched scan matches single-step execution bit-for-bit."""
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
    _assert_bit_exact_results(res_scan, res_single)


@requires_jax
@pytest.mark.parametrize("num_models", [1, 3])
def test_scan_sample_rejection_bit_exact_parity(monkeypatch, make_mixed_sources, num_models):
    """Likelihood-based sample rejection fires on the exact same iterations under scan."""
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
