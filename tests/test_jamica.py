"""Tests for jamica package."""

import os
import subprocess
import sys

import numpy as np
import pytest

import jamica.solver as solver_module


def test_fit_random_data():
    """Test basic fitting on random data."""
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(42)
    n_channels, n_samples = 4, 500
    data = rng.randn(n_channels, n_samples)

    config = AmicaConfig(
        max_iter=20,
        num_mix_comps=2,
        do_newton=False,
    )
    model = Amica(config=config, random_state=42)
    result = model.fit(data)

    assert result.unmixing_matrix_white_.shape == (n_channels, n_channels)
    assert result.mixing_matrix_white_.shape == (n_channels, n_channels)
    assert result.unmixing_matrix_sensor_.shape == (n_channels, n_channels)
    assert result.mixing_matrix_sensor_.shape == (n_channels, n_channels)
    assert len(result.log_likelihood) > 0


def test_transform_inverse():
    """Test that transform + inverse_transform reconstructs data."""
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(42)
    n_channels, n_samples = 4, 500
    data = rng.randn(n_channels, n_samples)

    config = AmicaConfig(max_iter=20, num_mix_comps=2, do_newton=False)
    model = Amica(config=config, random_state=42)
    model.fit(data)

    sources = model.transform(data)
    assert sources.shape == (n_channels, n_samples)

    recon = model.inverse_transform(sources)
    assert recon.shape == (n_channels, n_samples)

    # Linear unmix→remix is algebraically exact; residual should be at machine-eps level.
    fro_norm_rel = np.linalg.norm(data - recon, "fro") / np.linalg.norm(data, "fro")
    assert fro_norm_rel < 1e-12, (
        f"Round-trip Frobenius relative residual too high: {fro_norm_rel:.2e}"
    )


def test_ll_increases():
    """Test that log-likelihood generally increases over iterations."""
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(123)
    n_channels, n_samples = 4, 1000
    # Create data with some structure (mixed sources)
    S = rng.laplace(size=(n_channels, n_samples))
    A = rng.randn(n_channels, n_channels)
    data = A @ S

    config = AmicaConfig(max_iter=100, num_mix_comps=3, do_newton=True)
    model = Amica(config=config, random_state=42)
    result = model.fit(data)

    ll = result.log_likelihood
    assert len(ll) > 10
    # LL at end should be higher than at start (allowing some tolerance)
    assert ll[-1] > ll[5], "Log-likelihood should increase over training"


"""Test the Picard-compatible functional API."""


@pytest.mark.filterwarnings("ignore:JAMICA did not converge")
def test_amica_function():
    """Test amica() functional API returns correct shapes."""
    from jamica import amica

    rng = np.random.RandomState(42)
    n_components, n_samples = 4, 500
    # picard convention: (n_features, n_samples)
    X = rng.randn(n_components, n_samples)

    K, W, Y = amica(X, max_iter=20, num_mix=2)
    assert K is None
    assert W.shape == (n_components, n_components)
    assert Y.shape == (n_components, n_samples)


@pytest.mark.filterwarnings("ignore:JAMICA did not converge")
def test_amica_return_n_iter():
    """Test return_n_iter flag."""
    from jamica import amica

    rng = np.random.RandomState(42)
    X = rng.randn(4, 500)

    K, W, Y, n_iter = amica(X, max_iter=20, num_mix=2, return_n_iter=True)
    assert K is None
    assert W.shape == (4, 4)
    assert Y.shape == (4, 500)
    assert isinstance(n_iter, int)
    assert n_iter > 0


"""Test actual source separation quality."""


def test_separate_laplacian_sources():
    """Test separation of known Laplacian sources."""
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(0)
    n_sources, n_samples = 3, 5000

    # Generate independent Laplacian sources
    S = rng.laplace(size=(n_sources, n_samples))

    # Random mixing
    A_true = rng.randn(n_sources, n_sources)
    X = A_true @ S

    config = AmicaConfig(max_iter=500, num_mix_comps=3, do_newton=True)
    model = Amica(config=config, random_state=42)
    result = model.fit(X)

    # Recover sources
    _ = model.transform(X)

    # Check Amari index (permutation-invariant separation quality)
    # Perfect separation: each row/col of W @ A_true has one dominant entry
    C = result.unmixing_matrix_white_ @ result.whitener_ @ A_true
    # Normalize rows and columns
    C = C / np.max(np.abs(C), axis=1, keepdims=True)

    # Amari index: sum of (sum/max - 1) for rows and cols
    row_ratios = np.sum(np.abs(C), axis=1) / np.max(np.abs(C), axis=1) - 1
    col_ratios = np.sum(np.abs(C), axis=0) / np.max(np.abs(C), axis=0) - 1
    amari = (np.mean(row_ratios) + np.mean(col_ratios)) / 2

    assert amari < 0.3, f"Amari index too high ({amari:.3f}), poor separation"


"""Test explicit matrix naming and consistency."""


def test_matrix_shapes_and_consistency():
    """Test all four matrices have correct shapes and are consistent."""
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(42)
    n_channels, n_samples = 6, 2000
    S = rng.laplace(size=(n_channels, n_samples))
    A_true = rng.randn(n_channels, n_channels)
    data = A_true @ S

    config = AmicaConfig(max_iter=50, num_mix_comps=2, do_newton=False)
    model = Amica(config=config, random_state=42)
    result = model.fit(data)

    # White-space matrices are square (n_comp x n_comp)
    assert result.unmixing_matrix_white_.shape == (n_channels, n_channels)
    assert result.mixing_matrix_white_.shape == (n_channels, n_channels)

    # Sensor-space matrices bridge channels and components
    assert result.unmixing_matrix_sensor_.shape == (n_channels, n_channels)
    assert result.mixing_matrix_sensor_.shape == (n_channels, n_channels)

    # W_white @ A_white ≈ I (algebraic identity; machine-eps level)
    WA = result.unmixing_matrix_white_ @ result.mixing_matrix_white_
    np.testing.assert_allclose(WA, np.eye(n_channels), atol=1e-12)

    # sensor unmixing = W_white @ sphere
    expected_sensor = result.unmixing_matrix_white_ @ result.whitener_
    np.testing.assert_allclose(result.unmixing_matrix_sensor_, expected_sensor, atol=1e-10)

    # sensor mixing = desphere @ A_white
    expected_mix = result.dewhitener_ @ result.mixing_matrix_white_
    np.testing.assert_allclose(result.mixing_matrix_sensor_, expected_mix, atol=1e-10)


def test_sensor_roundtrip():
    """Test mixing_sensor @ unmixing_sensor ≈ I for full-rank data."""
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(42)
    n_channels, n_samples = 4, 1000
    data = rng.randn(n_channels, n_samples)

    config = AmicaConfig(max_iter=20, num_mix_comps=2, do_newton=False)
    model = Amica(config=config, random_state=42)
    result = model.fit(data)

    # mixing_sensor @ unmixing_sensor should be identity to machine precision
    product = result.mixing_matrix_sensor_ @ result.unmixing_matrix_sensor_
    np.testing.assert_allclose(product, np.eye(n_channels), atol=1e-12)


"""Test configuration validation."""


def test_defaults():
    """Test default config values match literature recommendations."""
    from jamica import AmicaConfig

    cfg = AmicaConfig()
    assert cfg.max_iter == 2000
    assert cfg.num_mix_comps == 3
    assert cfg.do_newton
    assert cfg.newt_start == 50
    assert cfg.rejstart == 2
    assert cfg.rejint == 3
    assert cfg.rejsig == 3.0


def test_invalid_config():
    """Test that invalid config raises errors."""
    from jamica import AmicaConfig

    with pytest.raises(ValueError):
        AmicaConfig(num_models=0)
    with pytest.raises(ValueError):
        AmicaConfig(minrho=0.5)
    with pytest.raises(ValueError):
        AmicaConfig(maxrho=3.0)
    with pytest.raises(ValueError, match="dtype"):
        AmicaConfig(dtype="float16")
    with pytest.raises(ValueError, match="max_iter"):
        AmicaConfig(max_iter=0)
    with pytest.raises(ValueError, match="max_iter"):
        AmicaConfig(max_iter=1.5)
    with pytest.raises(ValueError, match="pcakeep"):
        AmicaConfig(pcakeep=0)
    with pytest.raises(ValueError, match="pcakeep"):
        AmicaConfig(pcakeep=2.5)


def test_random_state_validation():
    """Random state errors are raised at construction, not late in fit."""
    from jamica import Amica

    with pytest.raises(TypeError, match="random_state"):
        Amica(random_state="not an RNG")
    with pytest.raises(TypeError, match="random_state"):
        Amica(random_state=True)
    with pytest.raises(ValueError, match="non-negative"):
        Amica(random_state=-1)


@pytest.mark.parametrize(
    "bad_data,label",
    [
        (np.full((4, 100), np.nan), "all-NaN"),
        (np.full((4, 100), np.inf), "all-Inf"),
        (np.full((4, 100), -np.inf), "all-neg-Inf"),
        # one bad sample injected into otherwise clean data
        (lambda: _inject(np.random.RandomState(0).randn(4, 100), 0, 50, np.nan), "one-NaN"),
        (lambda: _inject(np.random.RandomState(0).randn(4, 100), 1, 20, np.inf), "one-Inf"),
    ],
    ids=["all-NaN", "all-Inf", "all-neg-Inf", "one-NaN", "one-Inf"],
)
def test_nonfinite_input_raises(bad_data, label):
    """Fit must raise ValueError on NaN or Inf input."""
    from jamica import Amica, AmicaConfig

    data = bad_data() if callable(bad_data) else bad_data
    model = Amica(AmicaConfig(max_iter=2), random_state=0)
    with pytest.raises(ValueError, match="non-finite"):
        model.fit(data)


def _inject(arr, row, col, value):
    arr[row, col] = value
    return arr


"""Test sample rejection feature."""


def test_rejection_enabled():
    """Test that rejection runs without errors when enabled."""
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(42)
    n_channels, n_samples = 4, 1000
    data = rng.randn(n_channels, n_samples)
    # Add some outliers
    data[:, :10] *= 100

    config = AmicaConfig(
        max_iter=30,
        num_mix_comps=2,
        do_reject=True,
        rejstart=2,
        rejint=3,
        rejsig=3.0,
        numrej=3,
        do_newton=False,
    )
    model = Amica(config=config, random_state=42)
    result = model.fit(data)

    assert result is not None
    assert len(result.log_likelihood) > 0


"""Chunked E-step should match full-batch within float64 rounding."""


def test_chunked_loglik_additivity():
    """sum(compute_loglik_chunk) across halves == compute_total_loglikelihood."""
    from jamica.backend import jnp
    from jamica.likelihood import (
        compute_loglik_chunk,
        compute_total_loglikelihood,
    )

    rng = np.random.RandomState(0)
    n_comp, n_mix, n_samp = 4, 3, 10000
    y = rng.randn(n_comp, n_samp)
    W = np.eye(n_comp) + 0.01 * rng.randn(n_comp, n_comp)
    alpha = np.ones((n_mix, n_comp)) / n_mix
    mu = rng.randn(n_mix, n_comp) * 0.1
    beta = np.ones((n_mix, n_comp)) + 0.05 * rng.randn(n_mix, n_comp)
    rho = np.full((n_mix, n_comp), 1.5)

    ll_full = float(
        compute_total_loglikelihood(
            jnp.asarray(y),
            jnp.asarray(W),
            jnp.asarray(alpha),
            jnp.asarray(mu),
            jnp.asarray(beta),
            jnp.asarray(rho),
            log_det_sphere=0.3,
        )
    )
    ll_h1, n1 = compute_loglik_chunk(
        jnp.asarray(y[:, :5000]),
        jnp.asarray(W),
        jnp.asarray(alpha),
        jnp.asarray(mu),
        jnp.asarray(beta),
        jnp.asarray(rho),
        log_det_sphere=0.3,
    )
    ll_h2, n2 = compute_loglik_chunk(
        jnp.asarray(y[:, 5000:]),
        jnp.asarray(W),
        jnp.asarray(alpha),
        jnp.asarray(mu),
        jnp.asarray(beta),
        jnp.asarray(rho),
        log_det_sphere=0.3,
    )
    ll_merged = float((ll_h1 + ll_h2) / (n1 + n2) / n_comp)
    assert abs(ll_full - ll_merged) < 1e-12


def test_chunked_matches_fullbatch_synthetic():
    """Chunked vs full-batch: W and LL agree within rounding after 50 iters."""
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(42)
    n_src, n_samp = 4, 5000
    srcs = np.stack(
        [
            rng.laplace(size=n_samp),
            rng.standard_t(df=3, size=n_samp),
            rng.laplace(size=n_samp) * 1.5,
            np.sign(rng.randn(n_samp)) * rng.exponential(size=n_samp),
        ]
    )[:n_src]
    srcs = srcs / srcs.std(axis=1, keepdims=True)
    A_true = rng.randn(n_src, n_src)
    A_true = A_true / np.linalg.norm(A_true, axis=0, keepdims=True)
    x = A_true @ srcs

    cfg_kw = {
        "num_models": 1,
        "num_mix_comps": 3,
        "max_iter": 50,
        "dtype": "float64",
        "pcakeep": n_src,
    }
    res_full = Amica(AmicaConfig(**cfg_kw, chunk_size=None), random_state=42).fit(x)
    res_chunk = Amica(AmicaConfig(**cfg_kw, chunk_size=1024), random_state=42).fit(x)

    W_full = np.asarray(res_full.unmixing_matrix_white_)
    W_chunk = np.asarray(res_chunk.unmixing_matrix_white_)
    rel_err = np.max(np.abs(W_chunk - W_full)) / np.max(np.abs(W_full))
    assert rel_err < 1e-4, f"Chunked W diverged from full-batch: rel_err={rel_err:.2e}"

    ll_full = float(np.asarray(res_full.log_likelihood)[-1])
    ll_chunk = float(np.asarray(res_chunk.log_likelihood)[-1])
    assert abs(ll_full - ll_chunk) < 1e-5, (
        f"Final LL diverged: full={ll_full:.8f} chunk={ll_chunk:.8f}"
    )


def _accum_args(n_comp=8, n_mix=3, n_samples=5000, seed=3):
    """State for the E-step accumulator: (data, c, W, alpha, mu, beta, rho).

    Arrays come from the package's backend module rather than from ``jax.numpy``
    directly, so they follow whichever backend the run selected. Importing jax
    here would hand real JAX arrays to a NumPy-backend fit, which fails in ways
    that look like bugs in the code under test rather than in the fixture.
    """
    from jamica.backend import jnp

    rng = np.random.default_rng(seed)
    return (
        jnp.asarray(rng.laplace(size=(n_comp, n_samples))),
        jnp.asarray(rng.normal(size=n_comp) * 0.01),
        jnp.asarray(np.eye(n_comp) + rng.normal(size=(n_comp, n_comp)) * 0.01),
        jnp.asarray(np.full((n_mix, n_comp), 1.0 / n_mix)),
        jnp.asarray(rng.normal(size=(n_mix, n_comp)) * 0.1),
        jnp.asarray(np.ones((n_mix, n_comp))),
        jnp.asarray(np.full((n_mix, n_comp), 1.5)),
    )


def test_accumulate_stats_unblocked_matches_direct_call():
    """block_size=None must reproduce the plain full-batch call exactly.

    This is the default path, so "numerically equivalent" is not the bar --
    every result produced before blocking existed came through it.
    """
    from jamica.accumulators import ChunkStats, accumulate_stats, compute_chunk_stats

    data, c, W, alpha, mu, beta, rho = _accum_args()
    blocked = accumulate_stats(data, c, W, alpha, mu, beta, rho, 0.0, None, None)
    direct = compute_chunk_stats(data - c[:, None], W, alpha, mu, beta, rho, 0.0, None)
    for field in ChunkStats._fields:
        assert np.array_equal(
            np.asarray(getattr(blocked, field)), np.asarray(getattr(direct, field))
        ), f"unblocked path changed field {field}"


@pytest.mark.parametrize("block_size", [512, 1024, 1667, 2500])
def test_accumulate_stats_blocked_is_exact(block_size):
    """Blocking must be a regrouping of the same additions, not an approximation.

    On CPU and NumPy, a fori_loop over blocks accumulates the same partial sums
    in the same order as an explicit Python loop over the same blocks, so 11 of
    the 12 ``ChunkStats`` fields agree bit-for-bit. On JAX CPU, ``rho_numer``
    allows up to 2 ULP because XLA may contract ``acc + r_t * S`` into a single
    FMA inside the ``fori_loop`` (one rounding) while the Python reference
    rounds twice; this was observed with Compute Canada ``jaxlib 0.10.2`` on
    ``tamia``/``fir``, whereas PyPI ``jaxlib 0.12.1`` on GitHub's AVX-512
    runner (Xeon 8573C) is bit-exact. On GPU without
    ``--xla_gpu_deterministic_ops``, XLA parallel reductions inside
    ``fori_loop`` vs eager block calls can associate in different floating-point
    orders, so GPU checks float64 agreement to ``rtol=1e-12, atol=1e-12``
    (still >10 orders of magnitude tighter than a single dropped sample or tail
    block).
    """
    from jamica.accumulators import ChunkStats, accumulate_stats, add_stats, compute_chunk_stats
    from jamica.backend import HAS_JAX, jax

    data, c, W, alpha, mu, beta, rho = _accum_args()
    n_samples = data.shape[1]

    reference = None
    for start in range(0, n_samples, block_size):
        stats = compute_chunk_stats(
            data[:, start : min(start + block_size, n_samples)] - c[:, None],
            W,
            alpha,
            mu,
            beta,
            rho,
            0.0,
            None,
        )
        reference = stats if reference is None else add_stats(reference, stats)

    blocked = accumulate_stats(data, c, W, alpha, mu, beta, rho, 0.0, None, block_size)
    is_gpu = HAS_JAX and jax.default_backend() != "cpu"
    for field in ChunkStats._fields:
        got = np.asarray(getattr(blocked, field))
        want = np.asarray(getattr(reference, field))
        if is_gpu:
            # GPU XLA parallel reductions without --xla_gpu_deterministic_ops
            # are non-deterministic in floating-point association order between
            # fori_loop and eager block calls; 1e-12 covers float64 rounding
            # across 5,000 samples while catching any indexing/tail-block bug.
            np.testing.assert_allclose(
                got,
                want,
                rtol=1e-12,
                atol=1e-12,
                err_msg=(
                    f"blocked accumulation differs from the block-wise reference in {field} "
                    "(GPU non-deterministic parallel reduction tolerance)"
                ),
            )
        elif field == "rho_numer" and HAS_JAX:
            # XLA may contract `acc + r_t * S` into one FMA inside the
            # fori_loop (one rounding) while the Python reference rounds twice.
            # Observed with Compute Canada jaxlib 0.10.2 on tamia/fir; PyPI
            # jaxlib 0.12.1 on GitHub's AVX-512 runner (Xeon 8573C) is bit-exact.
            np.testing.assert_array_max_ulp(got, want, maxulp=2)
        else:
            assert np.array_equal(got, want), (
                f"blocked accumulation differs from the block-wise reference in {field}"
            )

    # The sample count must come out right whether or not the blocks divide evenly.
    assert float(np.asarray(blocked.n_chunk)) == pytest.approx(float(n_samples))


@pytest.mark.skipif(
    os.environ.get("JAMICA_NO_JAX") == "1",
    reason="reads XLA's compiled memory analysis, which only the JAX backend has",
)
def test_choose_chunk_size_does_not_understate_estep_cost():
    """The per-sample estimate must not be smaller than what the E-step allocates.

    The estimate exists to keep the hot buffers inside a memory budget; if it
    understates them the budget is silently exceeded, which is what a 5*C*K
    coefficient did (the compiler reports ~11.3*C*K doubles per sample).
    """
    from functools import partial

    import jax

    from jamica.accumulators import compute_chunk_stats

    # Explicitly select the XLA fused E-step so GPU runs measure the XLA memory
    # estimate too rather than dispatching to the register-resident Pallas GPU
    # kernel selected by estep="auto".
    fused_chunk_stats = partial(compute_chunk_stats, estep="fused")

    n_samples = 4000
    for n_comp, n_mix in ((8, 1), (8, 3), (16, 3), (16, 5)):
        data, c, W, alpha, mu, beta, rho = _accum_args(n_comp, n_mix, n_samples)
        compiled = (
            jax.jit(fused_chunk_stats)
            .lower(data - c[:, None], W, alpha, mu, beta, rho, 0.0)
            .compile()
        )
        actual = compiled.memory_analysis().temp_size_in_bytes / n_samples

        # Recover the estimate from a budget chosen to make the arithmetic exact.
        estimated = 8 * (1 + 2 * n_comp + 11 * n_comp * n_mix)
        assert estimated >= actual, (
            f"C={n_comp} K={n_mix}: estimate {estimated:.0f} B/sample understates "
            f"the measured {actual:.0f} B/sample"
        )
        # And on CPU it must stay within reach of reality, or chunks get
        # pointlessly small. On GPU, XLA fuses elementwise E-step operations
        # into substantially fewer temporary buffers than XLA CPU (e.g. ~385 vs
        # 840 B/sample at C=8, K=1), while the formula is calibrated for CPU's
        # ~11.3*C*K materialization.
        if jax.default_backend() == "cpu":
            assert estimated < 2.0 * actual, (
                f"C={n_comp} K={n_mix}: estimate {estimated:.0f} B/sample is more than "
                f"twice the measured {actual:.0f} B/sample"
            )

    # Guard the wiring too: a tiny budget must still produce a usable chunk.
    assert 1 <= solver_module._choose_chunk_size(n_samples, 16, 3) <= n_samples


@pytest.fixture
def tiny_data():
    """Very small data array for fast testing: 4 channels, 20 samples."""
    rng = np.random.RandomState(42)
    return rng.randn(4, 20)


def test_newton_path(tiny_data):
    """Test the full Newton correction path."""
    from jamica import Amica, AmicaConfig

    config = AmicaConfig(
        do_newton=True,
        newt_start=1,
        newt_ramp=1,
        max_iter=3,
    )
    solver = Amica(config, random_state=42)
    res = solver.fit(tiny_data)
    assert res.n_iter == 3


def test_n_iter_counts_guarded_attempts(tiny_data):
    """Numerically rejected steps still count as attempted iterations."""
    from jamica import Amica, AmicaConfig

    config = AmicaConfig(
        max_iter=5,
        lrate=1e20,
        minlrate=1e-30,
        dtype="float32",
        doscaling=False,
        do_newton=False,
        chunk_size=None,
        estep="fused",
        use_min_dll=False,
        use_grad_norm=False,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        result = Amica(config, random_state=42).fit(tiny_data)

    assert result.n_iter == 5
    assert result.log_likelihood.size < result.n_iter
    assert result.iteration_times.shape == (5,)
    assert result.elapsed_times.shape == (5,)
    assert np.all(np.isfinite(result.unmixing_matrix_white_))


def test_chunked_path(tiny_data):
    """Test accumulator path with time-axis chunking and Newton."""
    from jamica import Amica, AmicaConfig

    config = AmicaConfig(
        chunk_size=5,  # Smaller than n_samples (20)
        max_iter=2,
        do_newton=True,
        newt_start=1,
    )
    solver = Amica(config, random_state=42)
    res = solver.fit(tiny_data)
    assert res.n_iter == 2


def test_chunked_path_no_updates(tiny_data):
    """Test accumulator path with no parameter updates."""
    from jamica import Amica, AmicaConfig

    config = AmicaConfig(
        chunk_size=5,
        max_iter=1,
        update_alpha=False,
        update_mu=False,
        update_beta=False,
        update_rho=False,
        do_mean=False,
        doscaling=False,
    )
    solver = Amica(config, random_state=42)
    solver.fit(tiny_data)


# ---------------------------------------------------------------------------
# Auto chunk_size tests
# ---------------------------------------------------------------------------


def test_auto_chunk_size_returns_valid_int():
    """_choose_chunk_size returns int in [1, n_samples]."""
    cs = solver_module._choose_chunk_size(n_samples=10000, n_components=32, n_mix_comps=3)
    assert isinstance(cs, int)
    assert 1 <= cs <= 10000


def test_auto_chunk_size_bounded_by_n_samples():
    """_choose_chunk_size never exceeds n_samples."""
    cs = solver_module._choose_chunk_size(n_samples=100, n_components=4, n_mix_comps=3)
    assert cs <= 100


def test_auto_chunk_size_small_budget():
    """_choose_chunk_size returns small chunk when available RAM is tiny."""
    psutil = pytest.importorskip("psutil")
    from unittest.mock import MagicMock, patch

    mock_vmem = MagicMock()
    mock_vmem.available = 5 * 1024 * 1024  # 5 MiB
    with patch.object(psutil, "virtual_memory", return_value=mock_vmem):
        cs = solver_module._choose_chunk_size(
            n_samples=500_000, n_components=64, n_mix_comps=3, memory_fraction=1.0
        )
    assert cs < 500_000


def test_chunk_size_auto_config_accepted():
    """AmicaConfig accepts chunk_size='auto' without error."""
    from jamica.config import AmicaConfig

    cfg = AmicaConfig(chunk_size="auto")
    assert cfg.chunk_size == "auto"


def test_chunk_size_auto_config_rejects_bad_string():
    """AmicaConfig rejects unknown string for chunk_size."""
    from jamica.config import AmicaConfig

    with pytest.raises(ValueError, match="chunk_size"):
        AmicaConfig(chunk_size="bad")


@pytest.mark.parametrize(
    ("n_comp", "expected"),
    [
        (1, 4096),
        (4, 4096),
        (8, 4096),
        (9, 2048),
        (12, 2048),
        (16, 2048),
        (17, 1024),
        (32, 1024),
        (64, 1024),
        (128, 1024),
    ],
)
def test_numpy_target_block_component_scaling(n_comp, expected):
    """_numpy_target_block clamps largest power of 2 <= 32768 // C into [1024, 4096]."""
    assert solver_module._numpy_target_block(n_comp) == expected


def test_auto_chunk_size_numpy_vs_jax_cpu_and_explicit_override(monkeypatch):
    """NumPy CPU auto-blocking uses component-scaled B; JAX CPU stays 4096; explicit int wins."""
    from jamica import Amica, AmicaConfig

    # NumPy backend (not HAS_JAX): component-scaled cap in [1024, 4096]
    with monkeypatch.context() as m:
        m.setattr(solver_module, "HAS_JAX", False)
        for n_comp, expected in [
            (8, 4096),
            (12, 2048),
            (16, 2048),
            (32, 1024),
            (64, 1024),
            (128, 1024),
        ]:
            cs = solver_module._choose_chunk_size(
                n_samples=100_000,
                n_components=n_comp,
                n_mix_comps=3,
                device="cpu",
                prefer_blocking=True,
            )
            assert cs == expected

    # JAX CPU backend (HAS_JAX=True): _CPU_TARGET_BLOCK = 4096 unchanged across all C
    with monkeypatch.context() as m:
        m.setattr(solver_module, "HAS_JAX", True)
        for n_comp in (8, 12, 16, 32, 64, 128):
            cs = solver_module._choose_chunk_size(
                n_samples=100_000,
                n_components=n_comp,
                n_mix_comps=3,
                device="cpu",
                prefer_blocking=True,
            )
            assert cs == solver_module._CPU_TARGET_BLOCK == 4096

    # Explicit integer chunk_size override works in Amica.fit regardless of backend
    rng = np.random.default_rng(7)
    X = rng.laplace(size=(12, 5000))
    model = Amica(
        AmicaConfig(max_iter=1, do_newton=False, chunk_size=1500),
        random_state=0,
    )
    model.fit(X)
    assert model.effective_chunk_size_ == 1500


def test_numpy_subprocess_auto_chunk_size_and_override():
    """Fresh JAMICA_NO_JAX=1 subprocess resolves component-scaled auto block and honors int override."""
    import json
    import subprocess
    import sys

    code = (
        "import json, numpy as np, jamica\n"
        "from jamica import Amica, AmicaConfig\n"
        "assert not jamica.backend.HAS_JAX\n"
        "rng = np.random.default_rng(0)\n"
        "m12 = Amica(AmicaConfig(max_iter=1, do_newton=False, chunk_size='auto'), random_state=0)\n"
        "m12.fit(rng.laplace(size=(12, 5000)))\n"
        "m32 = Amica(AmicaConfig(max_iter=1, do_newton=False, chunk_size='auto'), random_state=0)\n"
        "m32.fit(rng.laplace(size=(32, 5000)))\n"
        "m_exp = Amica(AmicaConfig(max_iter=1, do_newton=False, chunk_size=3000), random_state=0)\n"
        "m_exp.fit(rng.laplace(size=(32, 5000)))\n"
        "print(json.dumps({'c12': m12.effective_chunk_size_, 'c32': m32.effective_chunk_size_, 'exp': m_exp.effective_chunk_size_}))\n"
    )
    env = {**os.environ, "JAMICA_NO_JAX": "1"}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res == {"c12": 2048, "c32": 1024, "exp": 3000}


def test_chunk_size_auto_fit_completes(tiny_data):
    """chunk_size='auto' fit runs without error."""
    from jamica import Amica, AmicaConfig

    res = Amica(AmicaConfig(chunk_size="auto", max_iter=3), random_state=42).fit(tiny_data)
    assert res.n_iter == 3


def test_chunk_size_auto_matches_fullbatch(tiny_data):
    """chunk_size='auto' on data that fits in RAM gives same W as full-batch."""
    from jamica import Amica, AmicaConfig

    kw = {"max_iter": 10, "dtype": "float64"}
    res_full = Amica(AmicaConfig(**kw, chunk_size=None), random_state=42).fit(tiny_data)
    res_auto = Amica(AmicaConfig(**kw, chunk_size="auto"), random_state=42).fit(tiny_data)
    np.testing.assert_allclose(
        np.asarray(res_auto.unmixing_matrix_white_),
        np.asarray(res_full.unmixing_matrix_white_),
        atol=1e-10,
    )


def test_chunk_size_auto_takes_chunked_path_when_forced():
    """chunk_size='auto' uses chunked E-step when psutil reports tiny RAM."""
    psutil = pytest.importorskip("psutil")
    from unittest.mock import MagicMock, patch

    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(0)
    srcs = rng.laplace(size=(4, 2000))
    x = rng.randn(4, 4) @ srcs

    mock_vmem = MagicMock()
    mock_vmem.available = 1 * 1024 * 1024  # 1 MiB — forces tiny chunk
    with patch.object(psutil, "virtual_memory", return_value=mock_vmem):
        res = Amica(
            AmicaConfig(chunk_size="auto", max_iter=5, dtype="float64"), random_state=42
        ).fit(x)
    assert res.n_iter == 5
    assert np.all(np.isfinite(np.asarray(res.unmixing_matrix_white_)))


def test_float32_dtype(tiny_data):
    """Test float32 precision mode."""
    from jamica import Amica, AmicaConfig

    config = AmicaConfig(dtype="float32", max_iter=2)
    solver = Amica(config, random_state=42)
    res = solver.fit(tiny_data)
    # Just ensure it ran, exact dtype might be float64 in fallback mode
    assert res.unmixing_matrix_white_.shape == (4, 4)


@pytest.mark.slow
def test_float32_matches_float64_parity():
    """float32 is a *fast* mode, not the reference: it must recover the same
    spatial filters as float64.

    This locks the local-GPU usability claim (Stage 3A: ``--dtype float32``
    halves memory and is faster on consumer GPUs without changing the
    solution). Uses a well-determined synthetic Laplacian mixture and the same
    worst-case matched-cosine gate as the JAX-vs-NumPy backend parity test.
    Slow because it runs two full 300-iteration fits.
    """
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(3)
    n_src, n_samp = 12, 8000
    S = rng.laplace(size=(n_src, n_samp))
    A_true = rng.randn(n_src, n_src)
    data = (A_true @ S).astype(np.float64)

    def _fit(dt):
        cfg = AmicaConfig(max_iter=300, num_mix_comps=3, do_newton=True, dtype=dt)
        return np.asarray(Amica(cfg, random_state=3).fit(data).unmixing_matrix_white_, dtype=float)

    W64 = _fit("float64")
    W32 = _fit("float32")

    min_sim = _align_and_compare(W64, W32)
    assert min_sim > 0.99, (
        f"float32 vs float64 worst matched component cosine: {min_sim:.4f} < 0.99"
    )


def test_pcakeep_reduces_components(tiny_data):
    """Test pcakeep reduces the component count."""
    from jamica import Amica, AmicaConfig

    config = AmicaConfig(pcakeep=2, max_iter=2)
    solver = Amica(config, random_state=42)
    res = solver.fit(tiny_data)
    assert res.unmixing_matrix_white_.shape == (2, 2)
    assert res.mean_.shape == (4,)
    assert res.whitener_.shape == (2, 4)


def test_fit_transform_and_inverse(tiny_data):
    """Test fit_transform output matches fit().transform() and inverse_transform works."""
    from jamica import Amica, AmicaConfig

    config = AmicaConfig(max_iter=2)
    solver1 = Amica(config, random_state=42)
    sources1 = solver1.fit_transform(tiny_data)

    solver2 = Amica(config, random_state=42)
    solver2.fit(tiny_data)
    sources2 = solver2.transform(tiny_data)

    np.testing.assert_allclose(sources1, sources2)

    reconstructed = solver2.inverse_transform(sources2)
    assert reconstructed.shape == tiny_data.shape

    # Test unfitted error
    unfitted = Amica(config)
    with pytest.raises(RuntimeError):
        unfitted.transform(tiny_data)
    with pytest.raises(RuntimeError):
        unfitted.inverse_transform(tiny_data)
    with pytest.raises(RuntimeError):
        unfitted.save("dummy")


def test_multimodel_runs(tiny_data):
    """Multi-model (num_models > 1) now runs and returns per-model results.

    (Previously asserted NotImplementedError; multi-model is implemented as of
    the multimodel-amica work — see tests/test_multimodel.py for the full
    parity + recovery suite.)
    """
    from jamica import Amica, AmicaConfig

    config = AmicaConfig(num_models=2, max_iter=3)
    solver = Amica(config, random_state=42)
    result = solver.fit(tiny_data)

    n_comp = result.unmixing_matrix_white_.shape[-1]
    # per-model leading axis of 2
    assert result.unmixing_matrix_white_.shape == (2, n_comp, n_comp)
    assert result.gm_.shape == (2,)
    assert np.isclose(result.gm_.sum(), 1.0, atol=1e-6)
    # model-posterior time-course present and normalized
    assert result.model_posteriors_ is not None
    assert result.model_posteriors_.shape == (2, tiny_data.shape[1])
    assert np.allclose(result.model_posteriors_.sum(axis=0), 1.0, atol=1e-6)


def test_checkpoint_save_load(tiny_data, tmp_path):
    """Test writing checkpoints and reloading."""
    from jamica import Amica, AmicaConfig

    config = AmicaConfig(
        outdir=tmp_path / "amica_out",
        max_iter=3,
        writestep=1,  # Write every iteration
    )
    solver = Amica(config, random_state=42)
    res_orig = solver.fit(tiny_data)

    # Load from checkpoint
    solver_loaded = Amica.load(tmp_path / "amica_out")
    res_loaded = solver_loaded.result_

    # Compare
    np.testing.assert_allclose(res_loaded.unmixing_matrix_white_, res_orig.unmixing_matrix_white_)

    # Test load missing dir
    with pytest.raises(FileNotFoundError):
        Amica.load(tmp_path / "nonexistent")

    # Test load missing W
    (tmp_path / "amica_out" / "W").unlink()
    with pytest.raises(FileNotFoundError):
        Amica.load(tmp_path / "amica_out")


def test_checkpoint_load_partial(tiny_data, tmp_path):
    """Test loading a directory where some optional files are missing."""
    from jamica import Amica, AmicaConfig

    config = AmicaConfig(max_iter=2)
    solver = Amica(config, random_state=42)
    solver.fit(tiny_data)
    solver.save(tmp_path / "amica_out2")

    # Delete optional files
    for fname in ["S", "A", "mean", "c", "alpha", "mu", "rho", "sbeta", "gm", "LL"]:
        if (tmp_path / "amica_out2" / fname).exists():
            (tmp_path / "amica_out2" / fname).unlink()

    solver_loaded = Amica.load(tmp_path / "amica_out2")
    res = solver_loaded.result_
    # Should fallback to defaults
    assert res.alpha_.shape == (1, 4)
    assert res.whitener_.shape == (4, 4)
    assert res.mean_.shape == (4,)
    assert res.log_likelihood.size == 0


def test_rejection_path(tiny_data):
    """Test outlier rejection path."""
    from jamica import Amica, AmicaConfig

    config = AmicaConfig(
        do_reject=True,
        rejstart=1,
        numrej=1,
        rejint=1,
        max_iter=2,
    )
    solver = Amica(config, random_state=42)
    res = solver.fit(tiny_data)
    assert res.n_iter == 2
    # Rejection ran (rejstart=1) → the mask is exposed over the input samples.
    assert res.sample_mask_ is not None
    assert res.sample_mask_.shape == (tiny_data.shape[1],)
    assert res.n_rejected_ == int((~res.sample_mask_).sum()) >= 0


def test_rejection_behavioral():
    """Behavioral checks for sample rejection on contaminated data.

    Assertions:
    - Output matrix shapes are correct (rejection is internal; outputs are full-rank).
    - W @ A ≈ I in whitened space (inverse relationship preserved after rejection).
    - Final LL is higher with rejection than without on spike-contaminated data.
    """
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(7)
    n_ch, n_samp = 6, 2000

    # Clean Laplacian sources
    S = rng.laplace(size=(n_ch, n_samp))
    A_true = rng.randn(n_ch, n_ch)
    data = A_true @ S

    # Inject large-amplitude spikes into 5% of samples
    n_spike = n_samp // 20
    spike_idx = rng.choice(n_samp, size=n_spike, replace=False)
    data_contaminated = data.copy()
    data_contaminated[:, spike_idx] *= 50.0

    shared_cfg = {
        "max_iter": 60,
        "num_mix_comps": 2,
        "do_newton": False,
        "rejstart": 10,
        "rejint": 5,
        "numrej": 3,
        "rejsig": 3.0,
    }

    solver_rej = Amica(AmicaConfig(**shared_cfg, do_reject=True), random_state=42)
    res_rej = solver_rej.fit(data_contaminated)

    solver_no = Amica(AmicaConfig(**shared_cfg, do_reject=False), random_state=42)
    res_no = solver_no.fit(data_contaminated)

    # Shape: rejection is internal; outputs always (n_ch, n_ch)
    assert res_rej.unmixing_matrix_white_.shape == (n_ch, n_ch)
    assert res_rej.mixing_matrix_white_.shape == (n_ch, n_ch)

    # W @ A ≈ I in whitened space
    WA = res_rej.unmixing_matrix_white_ @ res_rej.mixing_matrix_white_
    np.testing.assert_allclose(WA, np.eye(n_ch), atol=1e-10, err_msg="W @ A != I after rejection")

    # Rejection must improve final LL on contaminated data
    ll_rej = res_rej.log_likelihood[-1]
    ll_no = res_no.log_likelihood[-1]
    assert ll_rej > ll_no, (
        f"Rejection did not improve LL: with_reject={ll_rej:.4f}, no_reject={ll_no:.4f}"
    )

    # The rejected-sample mask is exposed and flags the planted spikes.
    mask = res_rej.sample_mask_
    assert mask is not None and mask.shape == (n_samp,) and mask.dtype == bool
    rejected = ~mask
    spike_recall = rejected[spike_idx].mean()  # planted spikes that got flagged
    assert spike_recall > 0.5, f"only {spike_recall:.0%} of planted spikes flagged"
    assert rejected.mean() < 0.2, f"rejected too much clean data: {rejected.mean():.0%}"
    assert res_rej.n_rejected_ == int(rejected.sum())
    # do_reject=False leaves the mask unset (no rejection ran).
    assert res_no.sample_mask_ is None and res_no.n_rejected_ == 0


def test_rejection_threshold_rule():
    """_reject_threshold: one-sided lower cut at mean - rejsig*std over the current
    good set, and monotone (a rejected sample is never re-accepted)."""
    lls = np.zeros(100)
    lls[50] = -10.0  # one clear low outlier
    mask0 = np.ones(100, dtype=bool)

    mask1, n1 = solver_module._reject_threshold(lls, mask0, rejsig=3.0)
    assert n1 == 1 and not mask1[50] and mask1.sum() == 99
    # Re-running over the new good set never re-accepts the rejected sample.
    mask2, _ = solver_module._reject_threshold(lls, mask1, rejsig=3.0)
    assert not mask2[50]
    assert mask2.sum() <= mask1.sum()  # monotone non-increasing good count


def test_rejection_no_reacceptance():
    """A sample rejected early is never re-accepted across rounds (Fortran-faithful)."""
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(3)
    data = rng.laplace(size=(5, 1500))
    data[:, 100] *= 80.0  # one extreme spike → rejected early
    cfg = AmicaConfig(
        max_iter=40, do_newton=False, do_reject=True, rejstart=5, rejint=5, numrej=3, rejsig=3.0
    )
    res = Amica(cfg, random_state=0).fit(data)
    assert res.sample_mask_ is not None
    assert not res.sample_mask_[100]  # the spike is rejected and stays rejected


def test_reject_weight_anchor():
    """All-ones weight ≡ unweighted: a do_reject fit that rejects nothing (rejsig
    huge) reproduces a no-rejection fit, and do_reject=False leaves the mask unset."""
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(1)
    data = rng.laplace(size=(4, 1000))

    res_no = Amica(AmicaConfig(max_iter=20, do_newton=False), random_state=0).fit(data)
    assert res_no.sample_mask_ is None and res_no.n_rejected_ == 0

    # rejsig huge → threshold far below every LL → nothing rejected → weight all 1s.
    cfg_rej = AmicaConfig(
        max_iter=20, do_newton=False, do_reject=True, rejstart=5, rejint=5, numrej=3, rejsig=1e6
    )
    res_rej = Amica(cfg_rej, random_state=0).fit(data)
    assert res_rej.sample_mask_ is not None and res_rej.n_rejected_ == 0
    assert res_rej.sample_mask_.all()
    # The all-ones weight path matches the unweighted path (modulo XLA reassociation).
    np.testing.assert_allclose(
        res_rej.unmixing_matrix_white_,
        res_no.unmixing_matrix_white_,
        rtol=1e-5,
        atol=1e-7,
    )


def test_rejection_chunked_matches_fused():
    """Rejection mask + W agree between the full-batch (fused) and chunked paths."""
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(5)
    data = rng.laplace(size=(5, 1200))
    spikes = [50, 600, 900]
    data[:, spikes] *= 60.0
    common = {
        "max_iter": 40,
        "do_newton": False,
        "do_reject": True,
        "rejstart": 8,
        "rejint": 6,
        "numrej": 2,
        "rejsig": 3.0,
    }

    res_full = Amica(AmicaConfig(**common, chunk_size=None), random_state=0).fit(data)
    res_chunk = Amica(AmicaConfig(**common, chunk_size=137), random_state=0).fit(data)

    # Both paths reject the spikes.
    for s in spikes:
        assert not res_full.sample_mask_[s] and not res_chunk.sample_mask_[s]
    # Masks agree on the vast majority (borderline clean samples may differ by a few
    # due to fused-vs-chunked float rounding in the per-sample LL).
    agree = (res_full.sample_mask_ == res_chunk.sample_mask_).mean()
    assert agree > 0.99, f"chunked/fused masks agree on only {agree:.3%}"
    np.testing.assert_allclose(
        res_full.unmixing_matrix_white_,
        res_chunk.unmixing_matrix_white_,
        rtol=1e-3,
        atol=1e-5,
    )


@pytest.mark.filterwarnings("ignore:JAMICA did not converge")
def test_amica_wrapper(tiny_data):
    """Test the picard-compatible amica() wrapper function."""
    # tiny_data is (n_channels, n_samples) — same as picard convention
    X = tiny_data

    K, W, Y, n_iter = solver_module.amica(X, max_iter=2, return_n_iter=True, random_state=42)
    assert K is None
    assert W.shape == (4, 4)
    assert Y.shape == X.shape
    assert n_iter == 2

    K2, W2, _Y2 = solver_module.amica(X, max_iter=1, return_n_iter=False)
    assert K2 is None
    assert W2.shape == (4, 4)


@pytest.mark.filterwarnings("ignore:JAMICA did not converge")
def test_amica_wrapper_whiten_true_applies_sphering():
    """Regression: whiten=True must undo the internal centring and sphering.

    With ``whiten=True`` the solver centres and spheres the data itself, so
    ``unmixing_matrix_white_`` operates on whitened data and cannot be applied
    to the raw X. A previous version returned ``Y = W @ X`` regardless, which
    silently produced wrong sources -- and returned ``K = None``, so the caller
    could not even recover the sphering matrix to correct it.

    Only the ``whiten=True`` path was affected. MNE always passes
    ``whiten=False`` on data it has pre-whitened itself, where ``Y = W @ X`` is
    correct by construction, so this never reached the MNE integration.
    """
    rng = np.random.default_rng(0)
    n, n_samples = 3, 3000
    sources = np.vstack(
        [
            rng.laplace(size=n_samples),
            rng.laplace(size=n_samples),
            np.sign(rng.normal(size=n_samples)) * rng.gamma(2, 1, n_samples),
        ]
    )
    sources = (sources - sources.mean(1, keepdims=True)) / sources.std(1, keepdims=True)
    # Deliberate non-zero offset so the mean subtraction is exercised too.
    X = rng.normal(size=(n, n)) @ sources + 5.0

    K, W, Y = solver_module.amica(X, n_components=n, whiten=True, max_iter=150, random_state=0)

    # K is the sphering matrix, not None, so Y is reproducible by the caller.
    assert K is not None
    assert K.shape == (n, n)
    np.testing.assert_allclose(Y, W @ (K @ (X - X.mean(axis=1, keepdims=True))), atol=1e-10)

    # The old behaviour applied the whitened-space unmixer to raw X.
    assert not np.allclose(Y, W @ X)

    # ...and the sources it returns now actually separate.
    corr = np.corrcoef(np.vstack([sources, np.asarray(Y)]))[:n, n:]
    assert np.abs(corr).max(axis=1).min() > 0.97

    # whiten=False is unchanged: nothing to undo, so W applies to X directly.
    K0, W0, Y0 = solver_module.amica(X, n_components=n, whiten=False, max_iter=20, random_state=0)
    assert K0 is None
    np.testing.assert_allclose(Y0, W0 @ X, atol=1e-10)


@pytest.mark.filterwarnings("ignore:JAMICA did not converge")
def test_picard_api_parity(tiny_data):
    """amica() return signature matches picard() exactly.

    Verifies that the same call MNE makes to picard() works identically
    with amica() — same X shape, same keyword args, same unpack pattern.
    Does not check numerical agreement (different algorithms).
    """
    picard_mod = pytest.importorskip("picard")
    # MNE passes data[:, sel].T → (n_components, n_samples)
    X = tiny_data  # (4, 200)

    # Exact MNE calling pattern: _, W, _, n_iter = func(X, whiten=False, return_n_iter=True, ...)
    K_p, W_p, Y_p, n_iter_p = picard_mod.picard(
        X, whiten=False, return_n_iter=True, random_state=42
    )
    K_a, W_a, Y_a, n_iter_a = solver_module.amica(
        X, whiten=False, return_n_iter=True, random_state=42, max_iter=2
    )

    # K: picard returns None when whiten=False
    assert K_p is None
    assert K_a is None

    # W and Y shapes must match
    assert W_a.shape == W_p.shape
    assert Y_a.shape == Y_p.shape

    # n_iter: both ints > 0
    assert isinstance(n_iter_a, int) and n_iter_a > 0
    assert isinstance(n_iter_p, int) and n_iter_p > 0

    # MNE unpack pattern works without error
    _, W_mne, _, _ = solver_module.amica(
        X, whiten=False, return_n_iter=True, random_state=42, max_iter=2
    )
    assert W_mne.shape == (X.shape[0], X.shape[0])


def test_result_to_mne(tiny_data, monkeypatch):
    """Test AmicaResult.to_mne(info) method."""
    import sys
    from unittest.mock import MagicMock

    from jamica import Amica, AmicaConfig

    # Mock MNE so we don't need real raw
    mne_mock = MagicMock()
    monkeypatch.setitem(sys.modules, "mne", mne_mock)

    class MockICA:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    mne_prep_mock = MagicMock()
    mne_prep_mock.ICA = MockICA
    monkeypatch.setitem(sys.modules, "mne.preprocessing", mne_prep_mock)

    config = AmicaConfig(max_iter=2)
    solver = Amica(config, random_state=42)
    res = solver.fit(tiny_data)

    mock_info = {"ch_names": ["EEG1", "EEG2", "EEG3", "EEG4"]}
    ica = res.to_mne(mock_info)

    assert ica.method == "amica"
    assert ica.n_components_ == 4


def test_checkpoint_resume_bit_exact(tmp_path):
    """50 iters + save + resume 50 iters must be bit-exact to a single 100-iter run.

    Requires lratefact=rholratefact=1.0 so lrate is constant (not affected by LL
    history which differs between the two runs), do_newton=False (no Newton lrate
    ramp), and do_mean=False (c=0 throughout; c is not restored by init_params).
    """
    from jamica import Amica, AmicaConfig

    rng = np.random.RandomState(0)
    n_ch, n_samp = 4, 2000
    S = rng.laplace(size=(n_ch, n_samp))
    A_true = rng.randn(n_ch, n_ch)
    data = (A_true @ S).astype(np.float64)

    shared = {
        "num_mix_comps": 2,
        "do_newton": False,
        "do_mean": False,
        "lratefact": 1.0,
        "rholratefact": 1.0,
    }

    # Run A: 100 iters straight through
    res_full = Amica(AmicaConfig(max_iter=100, **shared), random_state=42).fit(data)
    W_100 = res_full.unmixing_matrix_white_

    # Run B: 50 iters → save checkpoint
    ckpt = tmp_path / "ckpt"
    res_50 = Amica(
        AmicaConfig(max_iter=50, outdir=ckpt, writestep=50, **shared), random_state=42
    ).fit(data)

    # Resume from checkpoint for 50 more iters (supply A to avoid pinv(W)
    # round-trip drift on near-Laplacian components).
    init_params = {
        "A": res_50.mixing_matrix_white_,
        "alpha": res_50.alpha_,
        "mu": res_50.mu_,
        "sbeta": res_50.sbeta_,
        "rho": res_50.rho_,
    }
    res_resumed = Amica(AmicaConfig(max_iter=50, **shared), random_state=42).fit(
        data,
        init_weights=res_50.unmixing_matrix_white_,
        init_params=init_params,
    )
    W_50_50 = res_resumed.unmixing_matrix_white_

    # With "A" supplied, the resumed fit matches exactly (measured 0.0 on
    # JAX CPU and NumPy on macOS); atol=1e-6 is a safety margin.
    np.testing.assert_allclose(
        W_100,
        W_50_50,
        atol=1e-6,
        err_msg="50+50 checkpoint resume diverged from single 100-iter run",
    )


def test_init_params_A_requires_init_weights(tiny_data):
    """Passing init_params['A'] without init_weights raises ValueError."""
    from jamica import Amica, AmicaConfig

    n_ch = tiny_data.shape[0]
    with pytest.raises(ValueError, match="requires init_weights"):
        Amica(AmicaConfig(max_iter=1, do_newton=False), random_state=0).fit(
            tiny_data,
            init_params={"A": np.eye(n_ch, dtype=np.float64)},
        )


def test_init_params_A_rejects_wrong_shape(tiny_data):
    """Passing init_params['A'] with wrong shape raises ValueError."""
    from jamica import Amica, AmicaConfig

    n_ch = tiny_data.shape[0]
    with pytest.raises(ValueError, match=rf"must have shape \({n_ch}, {n_ch}\)"):
        Amica(AmicaConfig(max_iter=1, do_newton=False), random_state=0).fit(
            tiny_data,
            init_weights=np.eye(n_ch, dtype=np.float64),
            init_params={"A": np.eye(n_ch + 1, dtype=np.float64)},
        )


def test_solver_init_paths(tiny_data):
    """Test solver initialization paths with fixed init and initial params."""
    from jamica import Amica, AmicaConfig

    # Test fix_init
    config1 = AmicaConfig(fix_init=True, max_iter=1)
    solver1 = Amica(config1, random_state=42)
    solver1.fit(tiny_data)

    # Test init_weights and init_params
    W_init = np.eye(4)
    params = {
        "alpha": np.ones((1, 4)),
        "mu": np.zeros((1, 4)),
        "beta": np.ones((1, 4)),
        "rho": np.ones((1, 4)),
    }
    config2 = AmicaConfig(max_iter=1)
    solver2 = Amica(config2, random_state=42)
    solver2.fit(tiny_data, init_weights=W_init, init_params=params)


# ---------------------------------------------------------------------------
# Backend parity: JAX-CPU vs NumPy-CPU
# ---------------------------------------------------------------------------

_BACKEND_PARITY_SCRIPT = """
import os, sys, numpy as np
backend = sys.argv[1]   # "jax" or "numpy"
data_path = sys.argv[2]
out_path = sys.argv[3]

if backend == "numpy":
    os.environ["JAMICA_NO_JAX"] = "1"
else:
    os.environ.pop("JAMICA_NO_JAX", None)
    os.environ["JAX_PLATFORM_NAME"] = "cpu"

from jamica import Amica, AmicaConfig

data = np.load(data_path)
config = AmicaConfig(max_iter=100, num_mix_comps=2, do_newton=False)
solver = Amica(config, random_state=42)
result = solver.fit(data)
np.save(out_path, result.unmixing_matrix_white_)
"""


def _run_backend(backend, data_path, out_path):
    env = os.environ.copy()
    env.pop("JAMICA_NO_JAX", None)
    subprocess.run(
        [sys.executable, "-c", _BACKEND_PARITY_SCRIPT, backend, str(data_path), str(out_path)],
        check=True,
        env=env,
        capture_output=True,
    )


def _align_and_compare(W_ref, W_test):
    """Match rows by max-abs correlation; return max off-component residual."""
    n = W_ref.shape[0]
    # Normalise rows to unit norm for correlation
    W_r = W_ref / (np.linalg.norm(W_ref, axis=1, keepdims=True) + 1e-12)
    W_t = W_test / (np.linalg.norm(W_test, axis=1, keepdims=True) + 1e-12)
    corr = np.abs(W_r @ W_t.T)  # (n, n) absolute cosine similarities
    used = set()
    max_sim = []
    for i in range(n):
        row = corr[i].copy()
        for j in used:
            row[j] = -1
        best = int(np.argmax(row))
        max_sim.append(corr[i, best])
        used.add(best)
    return np.min(max_sim)  # worst matched component similarity


@pytest.mark.slow
def test_backend_parity_jax_vs_numpy(tmp_path):
    """JAX-CPU and NumPy backends must converge to equivalent unmixing matrices.

    Uses synthetic Laplacian data where the mixing solution is well-determined.
    Checks that every matched component pair has cosine similarity > 0.99.
    Marks slow because it spawns two subprocesses running 100 iterations each.
    """
    rng = np.random.RandomState(0)
    n_src, n_samp = 4, 3000
    S = rng.laplace(size=(n_src, n_samp))
    A_true = rng.randn(n_src, n_src)
    data = (A_true @ S).astype(np.float64)

    data_path = tmp_path / "data.npy"
    np.save(data_path, data)

    jax_out = tmp_path / "W_jax.npy"
    numpy_out = tmp_path / "W_numpy.npy"

    _run_backend("jax", data_path, jax_out)
    _run_backend("numpy", data_path, numpy_out)

    W_jax = np.load(jax_out)
    W_numpy = np.load(numpy_out)

    min_sim = _align_and_compare(W_jax, W_numpy)
    assert min_sim > 0.99, (
        f"Worst component cosine similarity between JAX-CPU and NumPy: {min_sim:.4f} < 0.99"
    )


def test_newton_fallback_mixed_density_improves_ll():
    """Mixed-density K=1 fit with non-PD Hessian fallbacks improves LL after newt_start."""
    from jamica import Amica, AmicaConfig

    rng = np.random.default_rng(42 + 20260716)
    n_ch, n_samp = 6, 4000
    sources = np.vstack(
        [
            rng.laplace(size=n_samp),
            rng.standard_t(df=5, size=n_samp),
            rng.normal(size=n_samp),
            rng.logistic(size=n_samp),
            rng.uniform(-np.sqrt(3), np.sqrt(3), size=n_samp),
            rng.laplace(scale=0.6, size=n_samp),
        ]
    )
    mixing = rng.normal(size=(n_ch, n_ch)) + 1.5 * np.eye(n_ch)
    data = mixing @ sources
    data -= data.mean(axis=1, keepdims=True)
    data /= data.std(axis=1, keepdims=True)

    cfg = AmicaConfig(
        num_models=1,
        num_mix_comps=1,
        max_iter=100,
        lrate=0.01,
        newtrate=1.0,
        newt_start=50,
        newt_ramp=10,
        do_newton=True,
        use_min_dll=False,
        use_grad_norm=False,
        sphere_type="zca",
        fix_init=True,
        chunk_size=None,
    )
    res = Amica(cfg).fit(data)
    assert res.n_iter == 100
    assert np.all(np.isfinite(res.log_likelihood))
    assert res.log_likelihood[-1] > res.log_likelihood[49]


@pytest.mark.parametrize("criterion", ["grad_norm", "min_dll"])
def test_early_stop_weights_match_final_log_likelihood(criterion):
    """An early-stopped fit returns parameters whose LL equals log_likelihood[-1]."""
    from jamica import Amica, AmicaConfig
    from jamica.backend import jnp
    from jamica.likelihood import compute_total_loglikelihood

    rng = np.random.default_rng(7)
    n_ch, n_samp = 4, 1000
    data = (rng.normal(size=(n_ch, n_ch)) @ rng.laplace(size=(n_ch, n_samp))).astype(np.float64)

    if criterion == "grad_norm":
        cfg = AmicaConfig(
            max_iter=50,
            do_newton=False,
            use_min_dll=False,
            use_grad_norm=True,
            min_grad_norm=1e-1,
            chunk_size=None,
        )
    else:
        cfg = AmicaConfig(
            max_iter=50,
            do_newton=False,
            use_min_dll=True,
            min_dll=1.0,
            max_incs=2,
            use_grad_norm=False,
            chunk_size=None,
        )

    solver = Amica(cfg, random_state=42)
    res = solver.fit(data)
    assert res.converged is True
    assert res.n_iter < cfg.max_iter

    data_white = res.whitener_ @ (data * res.data_scale - res.mean_[:, None])
    y = res.unmixing_matrix_white_ @ (data_white - res.c_[:, None])
    recomputed_ll = float(
        compute_total_loglikelihood(
            jnp.asarray(y),
            jnp.asarray(res.unmixing_matrix_white_),
            jnp.asarray(res.alpha_),
            jnp.asarray(res.mu_),
            jnp.asarray(res.sbeta_),
            jnp.asarray(res.rho_),
            solver.log_det_sphere,
        )
    )
    assert recomputed_ll == pytest.approx(float(res.log_likelihood[-1]), rel=1e-12, abs=1e-12)


def _make_schedule(**kw):
    """Build ``(ScheduleConfig, ScheduleState)`` from a single ``AmicaConfig``."""
    from jamica import AmicaConfig
    from jamica._schedule import make_initial_schedule_state, make_schedule_config

    cfg = AmicaConfig(**kw)
    return make_schedule_config(cfg), make_initial_schedule_state(cfg)


def test_schedule_min_dll_oscillation_and_newton_fallback_cap():
    """Schedule stops under ±1e-13 rounding oscillation and caps fallback lrate at lrate0."""
    from jamica._schedule import advance_schedule
    from jamica.backend import jnp

    # Rounding-noise oscillation around convergence must trigger min_dll after max_incs + 1 steps
    cfg_osc, st = _make_schedule(
        max_incs=10,
        min_dll=1e-9,
        use_min_dll=True,
        use_grad_norm=False,
        do_newton=False,
    )
    stop_iter = None
    for it in range(50):
        ll = -1.0 + (1e-13 if it % 2 == 0 else -1e-13)
        st, _, _, stop = advance_schedule(st, cfg_osc, jnp.asarray(ll), jnp.asarray(1.0), False, it)
        if bool(stop):
            stop_iter = it
            break
    assert stop_iter == 11
    assert float(st.lrate) > cfg_osc.minlrate

    # Non-PD Newton fallback caps lrate at lrate0 and resumes ramping from lrate0
    cfg_newt, st_n = _make_schedule(
        lrate=0.01,
        newtrate=1.0,
        newt_start=50,
        newt_ramp=10,
        do_newton=True,
        use_min_dll=False,
        use_grad_norm=False,
    )
    st_n = st_n._replace(lrate=jnp.asarray(0.5), ll_prev=jnp.asarray(-2.0))
    st_fb, lr_fb, _, _ = advance_schedule(
        st_n, cfg_newt, jnp.asarray(-1.9), jnp.asarray(1e-2), jnp.asarray(False), iteration=59
    )
    assert float(lr_fb) == pytest.approx(0.01, rel=1e-12)
    _, lr_next, _, _ = advance_schedule(
        st_fb, cfg_newt, jnp.asarray(-1.85), jnp.asarray(1e-2), jnp.asarray(True), iteration=60
    )
    assert float(lr_next) == pytest.approx(0.02, rel=1e-12)


def test_schedule_numdecs_cumulative_and_resets_at_newt_start():
    """numdecs is cumulative across LL increases and resets at 1-based newt_start."""
    from jamica._schedule import advance_schedule
    from jamica.backend import jnp

    cfg, st = _make_schedule(
        lrate=0.01,
        lratefact=0.5,
        max_decs=3,
        newt_start=10,
        do_newton=True,
        use_min_dll=False,
        use_grad_norm=False,
    )
    for it, ll, expected_decs in [
        (0, -2.0, 0),
        (1, -2.1, 1),  # 1st decrease
        (2, -1.9, 1),  # increase keeps numdecs
        (3, -1.95, 2),  # 2nd decrease
        (4, -1.8, 2),  # increase keeps numdecs
        (5, -1.85, 0),  # 3rd decrease hits max_decs -> ratchets lrate0 and resets numdecs
        (6, -1.9, 1),  # decrease -> numdecs=1
    ]:
        st, _, _, _ = advance_schedule(st, cfg, jnp.asarray(ll), jnp.asarray(1.0), False, it)
        assert int(st.numdecs) == expected_decs
    assert float(st.lrate0) == pytest.approx(0.005)

    # 1-based iteration 10 (index 9 == newt_start) resets numdecs to 0
    st, _, _, _ = advance_schedule(st, cfg, jnp.asarray(-1.7), jnp.asarray(1.0), True, 9)
    assert int(st.numdecs) == 0


def test_schedule_ll_decrease_decays_same_iteration():
    """An LL decrease decays lrate and rholrate on the same iteration."""
    from jamica._schedule import advance_schedule
    from jamica.backend import jnp

    cfg, st = _make_schedule(
        lrate=0.01,
        lratefact=0.25,
        rholrate=0.05,
        rholratefact=0.5,
        do_newton=False,
        newt_ramp=10,
        use_min_dll=False,
        use_grad_norm=False,
    )
    st, lr0, rlr0, _ = advance_schedule(st, cfg, jnp.asarray(-2.0), jnp.asarray(1.0), False, 0)
    assert float(lr0) == pytest.approx(0.01)
    assert float(rlr0) == pytest.approx(0.05)

    # Decrease on iter 2 (index 1): rholrate halves to 0.025 and lrate drops to
    # 0.0025 then ramps by min(1/newt_ramp, 0.0025) to 0.005 on the same step.
    st2, lr1, rlr1, _ = advance_schedule(st, cfg, jnp.asarray(-2.1), jnp.asarray(1.0), False, 1)
    assert float(rlr1) == pytest.approx(0.025)
    assert float(lr1) == pytest.approx(0.005)
    assert float(st2.rholrate) == pytest.approx(0.025)


def test_schedule_one_based_gates():
    """newt_start and rejstart use 1-based iteration counts."""
    from jamica._schedule import newton_active, rejection_due

    assert not bool(newton_active(True, 48, 50))
    assert bool(newton_active(True, 49, 50))
    assert not bool(newton_active(False, 60, 50))

    fired = [
        idx
        for idx in range(10)
        if rejection_due(True, idx, rejstart=2, rejint=3, rej_count=0, numrej=5)
    ]
    assert fired == [1, 4, 7]


def test_transform_inverse_handles_center_multimodel_and_meg_scale():
    """transform/inverse_transform round-trip with nonzero c_, M>1, and Tesla MEG scale."""
    from jamica import Amica, AmicaConfig

    rng = np.random.default_rng(13)
    X_shift = rng.laplace(size=(4, 500)) + np.array([3.0, -2.0, 1.5, -0.5])[:, None]

    # Single model with do_mean=False, update_c=True -> nonzero c_
    m1 = Amica(
        AmicaConfig(max_iter=5, do_mean=False, update_c=True, do_newton=False, chunk_size=None),
        random_state=0,
    )
    m1.fit(X_shift)
    assert np.linalg.norm(m1.result_.c_) > 0.1
    np.testing.assert_allclose(m1.inverse_transform(m1.transform(X_shift)), X_shift, atol=1e-10)

    # Multi-model: both model_idx=h and full 3D round-trip
    m2 = Amica(
        AmicaConfig(num_models=2, max_iter=5, do_newton=False, chunk_size=None),
        random_state=1,
    )
    m2.fit(X_shift)
    s_all = m2.transform(X_shift)
    assert s_all.shape == (2, 4, 500)
    rec_all = m2.inverse_transform(s_all)
    assert rec_all.shape == (2, 4, 500)
    for h in range(2):
        np.testing.assert_allclose(rec_all[h], X_shift, atol=1e-10)
        s_h = m2.transform(X_shift, model_idx=h)
        np.testing.assert_allclose(s_h, s_all[h], atol=1e-12)
        np.testing.assert_allclose(m2.inverse_transform(s_h, model_idx=h), X_shift, atol=1e-10)

    # Validation errors on model_idx and multi-model source shapes
    s1 = m1.transform(X_shift)
    with pytest.raises(IndexError):
        m1.transform(X_shift, model_idx=1)
    with pytest.raises(IndexError):
        m1.inverse_transform(s1, model_idx=1)
    with pytest.raises(IndexError):
        m2.transform(X_shift, model_idx=2)
    with pytest.raises(IndexError):
        m2.inverse_transform(s_all[0], model_idx=2)
    with pytest.raises(ValueError, match="Multi-model inverse_transform"):
        m2.inverse_transform(s_all[0])

    # _compute_sources also supports multi-model results without a c_ attribute
    from types import SimpleNamespace

    from jamica.solver import _compute_sources

    res_noc = SimpleNamespace(
        mean_=m2.result_.mean_,
        whitener_=m2.result_.whitener_,
        unmixing_matrix_white_=m2.result_.unmixing_matrix_white_,
        data_scale=m2.result_.data_scale,
    )
    assert _compute_sources(res_noc, X_shift).shape == (2, 4, 500)

    # Tesla MEG scale (1e-13 T) fits cleanly with exact log_det_sphere and round-trip
    X_meg = rng.laplace(size=(4, 500)) * 1e-13
    m_meg = Amica(AmicaConfig(max_iter=5, do_newton=False, chunk_size=None), random_state=2)
    res_meg = m_meg.fit(X_meg)
    assert np.all(np.isfinite(res_meg.log_likelihood))
    assert np.isfinite(m_meg.log_det_sphere)
    np.testing.assert_allclose(m_meg.inverse_transform(m_meg.transform(X_meg)), X_meg, rtol=1e-8)


def test_save_load_pca_scaled_and_multimodel(tmp_path):
    """save/load preserves pcakeep < n_channels, data_scale != 1, and num_models > 1."""
    from jamica import Amica, AmicaConfig

    rng = np.random.default_rng(17)

    # 1. Rectangular PCA reduction (pcakeep < n_channels) + large µV auto-scaling
    X_big = rng.laplace(size=(6, 400)) * 500.0
    m_pca = Amica(
        AmicaConfig(pcakeep=3, max_iter=3, do_newton=False, chunk_size=None), random_state=0
    )
    m_pca.fit(X_big)
    assert m_pca.result_.data_scale < 1.0
    m_pca.save(tmp_path / "pca_big")
    m_pca_loaded = Amica.load(tmp_path / "pca_big")
    assert m_pca_loaded.result_.whitener_.shape == (3, 6)
    assert m_pca_loaded.result_.mixing_matrix_sensor_.shape == (6, 3)
    assert m_pca_loaded.result_.data_scale == pytest.approx(m_pca.result_.data_scale)
    np.testing.assert_allclose(m_pca_loaded.transform(X_big), m_pca.transform(X_big), atol=1e-12)

    # 2. Multi-model (M=2) with rectangular PCA
    m_mm = Amica(
        AmicaConfig(num_models=2, pcakeep=4, max_iter=3, do_newton=False, chunk_size=None),
        random_state=1,
    )
    m_mm.fit(X_big)
    m_mm.save(tmp_path / "mm")
    m_mm_loaded = Amica.load(tmp_path / "mm")
    assert m_mm_loaded.config.num_models == 2
    assert m_mm_loaded.result_.unmixing_matrix_white_.shape == (2, 4, 4)
    assert m_mm_loaded.result_.mixing_matrix_sensor_.shape == (2, 6, 4)
    np.testing.assert_allclose(m_mm_loaded.transform(X_big), m_mm.transform(X_big), atol=1e-12)
    np.testing.assert_allclose(m_mm_loaded.result_.gm_, m_mm.result_.gm_, atol=1e-12)

    # Without jamica_meta.json, shapes still infer from the binary files
    (tmp_path / "mm" / "jamica_meta.json").unlink()
    m_mm_nometa = Amica.load(tmp_path / "mm")
    assert m_mm_nometa.result_.unmixing_matrix_white_.shape == (2, 4, 4)
    assert m_mm_nometa.result_.whitener_.shape == (4, 6)
    assert m_mm_nometa.result_.data_scale == 1.0

    # Partial checkpoints: infer n_channels from S, then A; default missing mu/sbeta/rho
    (tmp_path / "mm" / "mean").unlink()
    assert Amica.load(tmp_path / "mm").result_.whitener_.shape == (4, 6)
    (tmp_path / "mm" / "S").unlink()
    for fname in ("mu", "sbeta", "rho"):
        (tmp_path / "mm" / fname).unlink()
    res_partial = Amica.load(tmp_path / "mm").result_
    assert res_partial.mixing_matrix_sensor_.shape == (2, 6, 4)
    np.testing.assert_allclose(res_partial.mu_, 0.0)
    np.testing.assert_allclose(res_partial.sbeta_, 1.0)
    np.testing.assert_allclose(res_partial.rho_, 1.5)

    # Corrupt W size fails loudly
    np.zeros(5, dtype="<f8").tofile(tmp_path / "mm" / "W")
    with pytest.raises(ValueError, match="W file size"):
        Amica.load(tmp_path / "mm")


def test_benchmark_peak_rss_gib(monkeypatch):
    """Shared benchmark peak_rss_gib helper and Windows/psutil/unavailable fallbacks."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    measure_path = Path(__file__).resolve().parents[1] / "benchmarks" / "_measure.py"
    if not measure_path.is_file():
        pytest.skip("benchmarks/_measure.py is not packaged in sdist distributions")

    spec = importlib.util.spec_from_file_location("benchmarks._measure", measure_path)
    assert spec is not None and spec.loader is not None
    measure_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(measure_mod)
    peak_rss_gib = measure_mod.peak_rss_gib

    rss = peak_rss_gib()
    assert np.isfinite(rss) and rss > 0.0

    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        SimpleNamespace(
            Process=lambda: SimpleNamespace(
                memory_info=lambda: SimpleNamespace(peak_wset=2 * 1024**3)
            )
        ),
    )
    assert peak_rss_gib() == pytest.approx(2.0)

    monkeypatch.setitem(
        sys.modules,
        "psutil",
        SimpleNamespace(
            Process=lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1024**3))
        ),
    )
    assert peak_rss_gib() == pytest.approx(1.0)

    monkeypatch.setitem(sys.modules, "psutil", None)
    assert np.isnan(peak_rss_gib())
