"""Tests for the batched jax.lax.scan EM iteration loop in jamica.solver."""

from __future__ import annotations

import numpy as np
import pytest

import jamica.solver as solver
from jamica import Amica, AmicaConfig
from jamica.backend import HAS_JAX

requires_jax = pytest.mark.skipif(not HAS_JAX, reason="batched lax.scan loop requires JAX")


def _make_mixed_sources(n_comp: int = 4, n_samples: int = 1200, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    S = np.zeros((n_comp, n_samples), dtype=np.float64)
    for i in range(n_comp):
        if i % 3 == 0:
            S[i] = rng.laplace(0.0, 1.0, n_samples)
        elif i % 3 == 1:
            S[i] = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), n_samples)
        else:
            S[i] = rng.standard_t(df=4, size=n_samples)
    S /= np.std(S, axis=1, keepdims=True)
    A = rng.standard_normal((n_comp, n_comp))
    A /= np.linalg.norm(A, axis=0, keepdims=True)
    return A @ S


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


def test_steps_until_scan_boundary_respects_all_phase_events():
    """Boundary helper stops strictly before max_iter, newt_start, rejection, and checkpoints."""
    fn = solver._steps_until_scan_boundary

    # Stops at max_iter when no other boundaries intervene.
    assert (
        fn(
            23,
            30,
            do_newton=False,
            newt_start=50,
            do_reject=False,
            rejstart=2,
            rejint=3,
            rej_count=0,
            numrej=5,
            has_checkpoint=False,
            writestep=100,
        )
        == 7
    )

    # Stops before 1-based newt_start transition, then runs freely once in Newton phase.
    assert (
        fn(
            0,
            100,
            do_newton=True,
            newt_start=15,
            do_reject=False,
            rejstart=2,
            rejint=3,
            rej_count=0,
            numrej=5,
            has_checkpoint=False,
            writestep=100,
        )
        == 14
    )
    assert (
        fn(
            14,
            100,
            do_newton=True,
            newt_start=15,
            do_reject=False,
            rejstart=2,
            rejint=3,
            rej_count=0,
            numrej=5,
            has_checkpoint=False,
            writestep=100,
        )
        == 86
    )

    # Stops before rejstart, at rejection step (0), between rejections, and ignores once exhausted.
    assert (
        fn(
            0,
            100,
            do_newton=False,
            newt_start=50,
            do_reject=True,
            rejstart=15,
            rejint=12,
            rej_count=0,
            numrej=2,
            has_checkpoint=False,
            writestep=100,
        )
        == 14
    )
    assert (
        fn(
            14,
            100,
            do_newton=False,
            newt_start=50,
            do_reject=True,
            rejstart=15,
            rejint=12,
            rej_count=0,
            numrej=2,
            has_checkpoint=False,
            writestep=100,
        )
        == 0
    )
    assert (
        fn(
            15,
            100,
            do_newton=False,
            newt_start=50,
            do_reject=True,
            rejstart=15,
            rejint=12,
            rej_count=1,
            numrej=2,
            has_checkpoint=False,
            writestep=100,
        )
        == 11
    )
    assert (
        fn(
            26,
            100,
            do_newton=False,
            newt_start=50,
            do_reject=True,
            rejstart=15,
            rejint=12,
            rej_count=1,
            numrej=2,
            has_checkpoint=False,
            writestep=100,
        )
        == 0
    )
    assert (
        fn(
            27,
            100,
            do_newton=False,
            newt_start=50,
            do_reject=True,
            rejstart=15,
            rejint=12,
            rej_count=2,
            numrej=2,
            has_checkpoint=False,
            writestep=100,
        )
        == 73
    )

    # Stops strictly before checkpoint write iteration (it + 1) % writestep == 0.
    assert (
        fn(
            0,
            100,
            do_newton=False,
            newt_start=50,
            do_reject=False,
            rejstart=2,
            rejint=3,
            rej_count=0,
            numrej=5,
            has_checkpoint=True,
            writestep=15,
        )
        == 14
    )
    assert (
        fn(
            14,
            100,
            do_newton=False,
            newt_start=50,
            do_reject=False,
            rejstart=2,
            rejint=3,
            rej_count=0,
            numrej=5,
            has_checkpoint=True,
            writestep=15,
        )
        == 0
    )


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
def test_scan_single_model_bit_exact_parity(monkeypatch, dtype, chunk_size):
    """Single-model batched scan matches single-step execution bit-for-bit."""
    X = _make_mixed_sources(n_comp=4, n_samples=1000, seed=11)
    cfg = AmicaConfig(
        max_iter=35,
        dtype=dtype,
        chunk_size=chunk_size,
        newt_start=15,
        use_min_dll=False,
        use_grad_norm=False,
    )
    res_scan = Amica(cfg, random_state=0).fit(X)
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
def test_scan_multimodel_bit_exact_parity(monkeypatch, dtype, chunk_size):
    """Multi-model batched scan matches single-step execution bit-for-bit."""
    X = _make_mixed_sources(n_comp=4, n_samples=1000, seed=19)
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
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)
    _assert_bit_exact_results(res_scan, res_single)


@requires_jax
@pytest.mark.parametrize("num_models", [1, 3])
def test_scan_sample_rejection_bit_exact_parity(monkeypatch, num_models):
    """Likelihood-based sample rejection fires on the exact same iterations under scan."""
    X = _make_mixed_sources(n_comp=4, n_samples=1000, seed=23)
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
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)
    assert res_scan.n_rejected_ > 0
    _assert_bit_exact_results(res_scan, res_single)


@requires_jax
def test_scan_mid_block_convergence_bit_exact_parity(monkeypatch):
    """Convergence inside a scan block halts cleanly with bit-exact state and LL."""
    X = _make_mixed_sources(n_comp=4, n_samples=1000, seed=29)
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
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)
    assert res_scan.converged is True
    assert res_scan.n_iter < solver._SCAN_BLOCK_STEPS or res_scan.n_iter % 10 != 0
    _assert_bit_exact_results(res_scan, res_single)


@requires_jax
def test_scan_checkpoint_bit_exact_parity(monkeypatch, tmp_path):
    """Checkpoint files written at writestep boundaries match single-step execution."""
    X = _make_mixed_sources(n_comp=4, n_samples=800, seed=31)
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
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)
    assert 0 < len(res_scan.log_likelihood) < res_scan.n_iter
    assert np.all(np.isfinite(res_scan.unmixing_matrix_white_))
    _assert_bit_exact_results(res_scan, res_single)


@requires_jax
def test_scan_timing_invariants():
    """Scanned fits populate positive iteration_times and non-decreasing elapsed_times."""
    X = _make_mixed_sources(n_comp=4, n_samples=800, seed=37)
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
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)
    _assert_bit_exact_results(res_scan, res_single)


@requires_jax
def test_scan_reuses_two_compiled_graphs_across_tails_and_checkpoints(monkeypatch, tmp_path):
    """Dynamic n_steps reuses the pre-Newton and Newton scan graphs without calling _step_fn."""
    from jamica.backend import jax

    X = _make_mixed_sources(n_comp=4, n_samples=800, seed=41)
    cfg = AmicaConfig(
        max_iter=35,
        dtype="float64",
        chunk_size=400,
        newt_start=15,
        writestep=15,
        outdir=tmp_path / "ckpt",
        use_min_dll=False,
        use_grad_norm=False,
    )
    orig_body = solver._amica_step_fused_body
    orig_single = solver._amica_step_fused
    counts = {"body_traces": 0, "single_calls": 0}

    def _counting_body(*args, **kwargs):
        counts["body_traces"] += 1
        return orig_body(*args, **kwargs)

    def _counting_single(*args, **kwargs):
        counts["single_calls"] += 1
        return orig_single(*args, **kwargs)

    monkeypatch.setattr(solver, "_amica_step_fused_body", _counting_body)
    monkeypatch.setattr(solver, "_amica_step_fused", _counting_single)
    jax.clear_caches()
    try:
        res = Amica(cfg, random_state=0).fit(X)
        assert res.n_iter == 35
        assert counts["single_calls"] == 0
        assert counts["body_traces"] == 2
    finally:
        jax.clear_caches()


@requires_jax
def test_scan_isolates_compile_step_after_first_rejection_round(monkeypatch):
    """First masked iteration after rejection runs alone (n_steps=1) and matches single-step."""
    X = _make_mixed_sources(n_comp=4, n_samples=1000, seed=43)
    cfg = AmicaConfig(
        max_iter=35,
        dtype="float64",
        chunk_size=400,
        newt_start=25,
        do_reject=True,
        rejstart=5,
        rejint=10,
        numrej=2,
        use_min_dll=False,
        use_grad_norm=False,
    )
    orig_scan = solver._amica_scan_fused
    calls: list[tuple[int, int, bool]] = []

    def _recording_scan(*args, **kwargs):
        # start_iter is positional arg 11; sample_weight and n_steps are keyword args.
        calls.append((int(args[11]), int(kwargs["n_steps"]), kwargs["sample_weight"] is not None))
        return orig_scan(*args, **kwargs)

    monkeypatch.setattr(solver, "_amica_scan_fused", _recording_scan)
    res_scan = Amica(cfg, random_state=0).fit(X)

    monkeypatch.setattr(solver, "_amica_scan_fused", orig_scan)
    monkeypatch.setattr(solver, "_SCAN_BLOCK_STEPS", 1)
    res_single = Amica(cfg, random_state=0).fit(X)

    assert res_scan.n_rejected_ > 0
    _assert_bit_exact_results(res_scan, res_single)

    by_start = {start: (steps, has_mask) for start, steps, has_mask in calls}
    # Iter 0: fit start compile; Iter 4 (1-based 5): 1st rejection round;
    # Iter 5: first masked iteration must run alone to isolate mask-graph compilation.
    assert by_start[0] == (1, False)
    assert by_start[4] == (1, False)
    assert by_start[5] == (1, True)
    # Subsequent masked iterations batch normally (including after the 2nd rejection round).
    assert by_start[6][0] > 1 and by_start[6][1] is True
    assert by_start[14] == (1, True)
    assert by_start[15][0] > 1 and by_start[15][1] is True
    # Iter 24 (1-based 25): Newton entry with active mask also runs alone.
    assert by_start[24] == (1, True)
