"""Direct tests for jamica.accumulators module."""

from __future__ import annotations

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_inputs(n_comp=4, n_mix=3, n_chunk=1000):
    rng = np.random.RandomState(42)
    data_chunk = rng.randn(n_comp, n_chunk)
    W = np.eye(n_comp) + 0.01 * rng.randn(n_comp, n_comp)
    alpha = np.ones((n_mix, n_comp)) / n_mix
    mu = rng.randn(n_mix, n_comp) * 0.1
    beta = np.ones((n_mix, n_comp)) + 0.5
    rho = np.full((n_mix, n_comp), 1.5)
    log_det_sphere = 0.5
    return data_chunk, W, alpha, mu, beta, rho, log_det_sphere


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_zero_stats():
    from jamica.accumulators import zero_stats

    stats = zero_stats(n_comp=4, n_mix=3)

    # Check shape of gy_partial (n_comp, n_comp)
    assert np.asarray(stats.gy_partial).shape == (4, 4)
    assert float(np.sum(np.abs(np.asarray(stats.gy_partial)))) == 0.0

    # Check shape of mu_numer (n_mix, n_comp)
    assert np.asarray(stats.mu_numer).shape == (3, 4)
    assert float(np.sum(np.abs(np.asarray(stats.mu_numer)))) == 0.0

    # Check scalar n_chunk
    assert np.asarray(stats.n_chunk).ndim == 0
    assert float(stats.n_chunk) == 0.0


def test_add_stats():
    from jamica.accumulators import add_stats, zero_stats
    from jamica.backend import jnp

    stats1 = zero_stats(4, 3)
    stats2 = zero_stats(4, 3)

    # Modify some fields to test addition
    stats1 = stats1._replace(n_chunk=jnp.asarray(100.0), data_sum=jnp.ones(4) * 2.0)
    stats2 = stats2._replace(n_chunk=jnp.asarray(50.0), data_sum=jnp.ones(4) * 3.0)

    stats_sum = add_stats(stats1, stats2)

    assert float(stats_sum.n_chunk) == 150.0
    np.testing.assert_allclose(np.asarray(stats_sum.data_sum), np.ones(4) * 5.0)
    assert float(np.sum(np.abs(np.asarray(stats_sum.gy_partial)))) == 0.0


def test_compute_chunk_stats():
    from jamica.accumulators import compute_chunk_stats
    from jamica.backend import jnp

    n_comp, n_mix, n_chunk = 4, 3, 500
    (data_chunk, W, alpha, mu, beta, rho, log_det_sphere) = _make_mock_inputs(
        n_comp=n_comp, n_mix=n_mix, n_chunk=n_chunk
    )

    stats = compute_chunk_stats(
        jnp.asarray(data_chunk),
        jnp.asarray(W),
        jnp.asarray(alpha),
        jnp.asarray(mu),
        jnp.asarray(beta),
        jnp.asarray(rho),
        log_det_sphere,
    )

    # Verify scalar properties
    assert float(stats.n_chunk) == float(n_chunk)
    assert np.isfinite(float(stats.ll_sum))

    # Verify shapes
    assert np.asarray(stats.gy_partial).shape == (n_comp, n_comp)
    assert np.asarray(stats.sigma2_partial).shape == (n_comp,)
    assert np.asarray(stats.data_sum).shape == (n_comp,)

    # Mixture shapes
    assert np.asarray(stats.resp_sum).shape == (n_mix, n_comp)
    assert np.asarray(stats.mu_numer).shape == (n_mix, n_comp)
    assert np.asarray(stats.rho_numer).shape == (n_mix, n_comp)

    # All should be finite
    assert np.all(np.isfinite(np.asarray(stats.gy_partial)))
    assert np.all(np.isfinite(np.asarray(stats.mu_denom_le2)))


def test_chunk_stats_additivity():
    """Verify that adding two chunk stats equals computing stats on the full data."""
    from jamica.accumulators import add_stats, compute_chunk_stats
    from jamica.backend import jnp

    n_comp, n_mix, n_chunk = 4, 3, 1000
    (data, W, alpha, mu, beta, rho, log_det_sphere) = _make_mock_inputs(
        n_comp=n_comp, n_mix=n_mix, n_chunk=n_chunk
    )

    # Compute on full data
    stats_full = compute_chunk_stats(
        jnp.asarray(data),
        jnp.asarray(W),
        jnp.asarray(alpha),
        jnp.asarray(mu),
        jnp.asarray(beta),
        jnp.asarray(rho),
        log_det_sphere,
    )

    # Compute on halves
    mid = n_chunk // 2
    stats_h1 = compute_chunk_stats(
        jnp.asarray(data[:, :mid]),
        jnp.asarray(W),
        jnp.asarray(alpha),
        jnp.asarray(mu),
        jnp.asarray(beta),
        jnp.asarray(rho),
        log_det_sphere,
    )
    stats_h2 = compute_chunk_stats(
        jnp.asarray(data[:, mid:]),
        jnp.asarray(W),
        jnp.asarray(alpha),
        jnp.asarray(mu),
        jnp.asarray(beta),
        jnp.asarray(rho),
        log_det_sphere,
    )

    stats_sum = add_stats(stats_h1, stats_h2)

    # They should match exactly within floating point accuracy
    np.testing.assert_allclose(
        np.asarray(stats_full.gy_partial), np.asarray(stats_sum.gy_partial), atol=1e-10
    )
    np.testing.assert_allclose(
        np.asarray(stats_full.ll_sum), np.asarray(stats_sum.ll_sum), atol=1e-10
    )
    np.testing.assert_allclose(
        np.asarray(stats_full.mu_denom_le2), np.asarray(stats_sum.mu_denom_le2), atol=1e-10
    )
    assert float(stats_full.n_chunk) == float(stats_sum.n_chunk)


def test_finite_at_zero_activation_all_dtypes():
    """The GGD floor must be representable in the working dtype.

    At |y_scaled| == 0 with rho == 1 (the Laplacian endpoint, minrho), the shape
    power is evaluated as exp((rho-1)*log|y|). A literal 1e-300 floor underflows to
    0.0 in float32, so log|y| = -inf and (rho-1)*log|y| = 0*-inf = NaN (and the rho
    numerator's tmpy*log|y| = 0*-inf likewise). Regression guard: every accumulator
    must stay finite at the exact-zero activation for both rho endpoints in float32
    and float64.
    """
    from jamica.accumulators import compute_chunk_stats

    # Pass plain NumPy arrays (not jax.numpy): under the JAX backend the jitted function
    # traces them fine, and under the JAMICA_NO_JAX=1 fallback the stub vmap operates on NumPy
    # directly. Feeding real jax arrays here would break the fallback's np.take-based vmap.
    for dtype in (np.float32, np.float64):
        for rho_val in (1.0, 2.0):
            rng = np.random.RandomState(0)
            n_comp, n_mix, n_chunk = 4, 3, 32
            data_chunk = rng.randn(n_comp, n_chunk).astype(dtype)
            data_chunk[:, 0] = 0.0  # force y_scaled == 0 exactly (mu=0, W=I below)
            W = np.eye(n_comp, dtype=dtype)
            alpha = (np.ones((n_mix, n_comp)) / n_mix).astype(dtype)
            mu = np.zeros((n_mix, n_comp), dtype=dtype)
            beta = np.ones((n_mix, n_comp), dtype=dtype)
            rho = np.full((n_mix, n_comp), rho_val, dtype=dtype)
            stats = compute_chunk_stats(data_chunk, W, alpha, mu, beta, rho, 0.0)
            for field in stats._fields:
                arr = np.asarray(getattr(stats, field))
                assert np.all(np.isfinite(arr)), (
                    f"non-finite {field} at dtype={np.dtype(dtype).name}, rho={rho_val}"
                )


def test_mu_denom_le2_positive_near_zero_negative():
    """Near-zero negative y_scaled must not flip mu_denom_le2 negative."""
    from jamica.accumulators import compute_chunk_stats
    from jamica.multimodel import compute_chunk_stats_mm
    from jamica.updates import update_mu

    rng = np.random.default_rng(0)
    n_comp, n_mix, n_samp = 2, 2, 1000
    y = rng.normal(size=(n_comp, n_samp))
    y[0, 0] = -1e-13

    W = np.eye(n_comp, dtype=np.float64)
    alpha = np.full((n_mix, n_comp), 0.5, dtype=np.float64)
    mu = np.zeros((n_mix, n_comp), dtype=np.float64)
    beta = np.ones((n_mix, n_comp), dtype=np.float64)
    rho = np.full((n_mix, n_comp), 1.35, dtype=np.float64)

    stats = compute_chunk_stats(y, W, alpha, mu, beta, rho, 0.0)
    assert np.all(np.asarray(stats.mu_denom_le2) > 0.0)

    stats_mm = compute_chunk_stats_mm(
        y,
        W[None],
        np.zeros((1, n_comp), dtype=np.float64),
        alpha[None],
        mu[None],
        beta[None],
        rho[None],
        np.array([1.0], dtype=np.float64),
        0.0,
    )
    assert np.all(np.asarray(stats_mm.mu_denom_le2) > 0.0)

    resp = np.full((n_mix, n_samp), 0.5, dtype=np.float64)
    mu_new = np.asarray(update_mu(y[0], resp, mu[:, 0], beta[:, 0], rho[:, 0]))
    assert np.all(np.isfinite(mu_new))
    assert np.all(np.abs(mu_new) < 1.0)


@pytest.mark.parametrize(("rho_val", "rho_mode"), [(1.0, "laplace"), (2.0, "gaussian")])
@pytest.mark.parametrize("n_mix", [1, 3])
def test_compute_chunk_stats_rho_mode_matches_general(rho_val, rho_mode, n_mix):
    """Specialized laplace/gaussian rho_mode matches general on every stat field."""
    from jamica.accumulators import ChunkStats, compute_chunk_stats
    from jamica.backend import jnp

    data_chunk, W, alpha, mu, beta, _, log_det_sphere = _make_mock_inputs(
        n_comp=4, n_mix=n_mix, n_chunk=256
    )
    rho = np.full((n_mix, 4), rho_val, dtype=np.float64)
    rng = np.random.default_rng(7)
    weights = jnp.asarray((rng.random(256) > 0.15).astype(np.float64))

    ref = compute_chunk_stats(
        jnp.asarray(data_chunk),
        jnp.asarray(W),
        jnp.asarray(alpha),
        jnp.asarray(mu),
        jnp.asarray(beta),
        jnp.asarray(rho),
        log_det_sphere,
        weights,
        rho_mode="general",
        compute_rho=True,
    )
    got = compute_chunk_stats(
        jnp.asarray(data_chunk),
        jnp.asarray(W),
        jnp.asarray(alpha),
        jnp.asarray(mu),
        jnp.asarray(beta),
        jnp.asarray(rho),
        log_det_sphere,
        weights,
        rho_mode=rho_mode,
        compute_rho=True,
    )

    for field in ChunkStats._fields:
        np.testing.assert_allclose(
            np.asarray(getattr(got, field)),
            np.asarray(getattr(ref, field)),
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"mismatch in {field}",
        )


def test_compute_chunk_stats_compute_rho_false():
    """compute_rho=False zeroes rho_numer and preserves every other stat field."""
    from jamica.accumulators import ChunkStats, compute_chunk_stats
    from jamica.backend import jnp

    data_chunk, W, alpha, mu, beta, rho, log_det_sphere = _make_mock_inputs(
        n_comp=4, n_mix=3, n_chunk=256
    )
    ref = compute_chunk_stats(
        jnp.asarray(data_chunk),
        jnp.asarray(W),
        jnp.asarray(alpha),
        jnp.asarray(mu),
        jnp.asarray(beta),
        jnp.asarray(rho),
        log_det_sphere,
        compute_rho=True,
    )
    got = compute_chunk_stats(
        jnp.asarray(data_chunk),
        jnp.asarray(W),
        jnp.asarray(alpha),
        jnp.asarray(mu),
        jnp.asarray(beta),
        jnp.asarray(rho),
        log_det_sphere,
        compute_rho=False,
    )

    assert np.array_equal(np.asarray(got.rho_numer), np.zeros((3, 4)))
    for field in ChunkStats._fields:
        if field == "rho_numer":
            continue
        np.testing.assert_allclose(
            np.asarray(getattr(got, field)),
            np.asarray(getattr(ref, field)),
            rtol=1e-14,
            atol=1e-14,
            err_msg=f"compute_rho=False changed {field}",
        )


def test_compute_chunk_stats_invalid_rho_mode_raises():
    """Unknown rho_mode fails loudly with ValueError."""
    from jamica.accumulators import compute_chunk_stats
    from jamica.backend import jnp

    data_chunk, W, alpha, mu, beta, rho, log_det_sphere = _make_mock_inputs(
        n_comp=3, n_mix=2, n_chunk=32
    )
    with pytest.raises(ValueError, match="Unknown rho_mode"):
        compute_chunk_stats(
            jnp.asarray(data_chunk),
            jnp.asarray(W),
            jnp.asarray(alpha),
            jnp.asarray(mu),
            jnp.asarray(beta),
            jnp.asarray(rho),
            log_det_sphere,
            rho_mode="invalid",
        )


@pytest.mark.parametrize("block_size", [None, 100])
@pytest.mark.parametrize("use_weight", [False, True])
@pytest.mark.parametrize("data_is_f32", [True, False])
def test_accumulate_stats_mixed_matches_float64(block_size, use_weight, data_is_f32):
    """Mixed precision evaluates chunks in float32 and accumulates totals in float64."""
    from jamica.accumulators import ChunkStats, accumulate_stats
    from jamica.backend import jnp

    rng = np.random.default_rng(17)
    data_chunk, W, alpha, mu, beta, rho, _ = _make_mock_inputs(n_comp=4, n_mix=3, n_chunk=350)
    c = rng.standard_normal(4) * 0.05
    # Large log_det_sphere simulates EEG microvolt scaling (~1e-5 V): adding it
    # once in float64 after block accumulation preserves full precision.
    log_det_sphere = 500.0
    sw_np = (rng.random(350) > 0.15).astype(np.float64) if use_weight else None

    ref64 = accumulate_stats(
        jnp.asarray(data_chunk, dtype=jnp.float64),
        jnp.asarray(c, dtype=jnp.float64),
        jnp.asarray(W, dtype=jnp.float64),
        jnp.asarray(alpha, dtype=jnp.float64),
        jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(beta, dtype=jnp.float64),
        jnp.asarray(rho, dtype=jnp.float64),
        log_det_sphere,
        None if sw_np is None else jnp.asarray(sw_np, dtype=jnp.float64),
        block_size,
    )
    data_in_dtype = jnp.float32 if data_is_f32 else jnp.float64
    sw_in = None if sw_np is None else jnp.asarray(sw_np, dtype=data_in_dtype)
    got = accumulate_stats(
        jnp.asarray(data_chunk, dtype=data_in_dtype),
        jnp.asarray(c, dtype=jnp.float64),
        jnp.asarray(W, dtype=jnp.float64),
        jnp.asarray(alpha, dtype=jnp.float64),
        jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(beta, dtype=jnp.float64),
        jnp.asarray(rho, dtype=jnp.float64),
        log_det_sphere,
        sw_in,
        block_size,
        estep_dtype=jnp.float32,
    )

    # Every field matches float64 within 1e-4 except mu_denom_le2, which sums
    # u * rho * |y_scaled|^(rho - 2) and amplifies float32 input rounding near
    # y_scaled == 0 (measured max relative difference 1.33e-4 on this fixture;
    # 5e-4 bounds it without masking real errors).
    for field in ChunkStats._fields:
        arr = np.asarray(getattr(got, field))
        assert arr.dtype == np.float64, f"mixed ChunkStats.{field} must be float64, got {arr.dtype}"
        assert np.all(np.isfinite(arr)), f"mixed ChunkStats.{field} contains non-finite values"
        rtol = 5e-4 if field == "mu_denom_le2" else 1e-4
        np.testing.assert_allclose(
            arr,
            np.asarray(getattr(ref64, field)),
            rtol=rtol,
            atol=1e-4,
            err_msg=f"mixed accumulate_stats diverged from float64 in {field}",
        )
    assert float(np.asarray(got.n_chunk)) == float(np.asarray(ref64.n_chunk))


def test_accumulate_stats_mixed_ll_sum_accumulates_in_float64():
    """Mixed-mode accumulate_stats sums per-sample log-likelihoods in float64.

    Regression guard for float32 within-chunk LL-summation quantization: before
    ``acc_dtype=float64`` was applied to ``source_ll`` summation, full-batch
    mixed ``ll_sum`` quantized to float32 precision (~6e-3 error vs the float64
    sum of the same per-sample float32 log-likelihoods and ~1e-2 discrepancy vs
    ``block_size=1024`` on this 6 x 4,864 fixture).
    """
    from jamica._ggd import fused_component_estep
    from jamica.accumulators import accumulate_stats
    from jamica.backend import HAS_JAX, jax, jnp
    from jamica.likelihood import compute_log_det_W

    rng = np.random.default_rng(7)
    # 4,864 = 19 * 256 (exact multiple of the 256-sample GPU Pallas tile so
    # there is no mixed Pallas/XLA tail split) and 4 * 1024 + 768 (non-trivial
    # remainder tail for block_size=1024).
    n_comp, n_mix, n_samples = 6, 3, 4864
    X = rng.standard_normal((n_comp, n_comp)) @ rng.laplace(size=(n_comp, n_samples))
    data_f32 = jnp.asarray(X, dtype=jnp.float32)

    c = jnp.zeros(n_comp, dtype=jnp.float64)
    W = jnp.asarray(
        np.eye(n_comp) + 0.05 * rng.standard_normal((n_comp, n_comp)), dtype=jnp.float64
    )
    alpha = jnp.full((n_mix, n_comp), 1.0 / n_mix, dtype=jnp.float64)
    mu = jnp.zeros((n_mix, n_comp), dtype=jnp.float64)
    beta = jnp.ones((n_mix, n_comp), dtype=jnp.float64)
    rho = jnp.full((n_mix, n_comp), 1.5, dtype=jnp.float64)

    ll_full = float(
        accumulate_stats(
            data_f32, c, W, alpha, mu, beta, rho, 0.0, None, None, estep_dtype=jnp.float32
        ).ll_sum
    )
    ll_blocked = float(
        accumulate_stats(
            data_f32, c, W, alpha, mu, beta, rho, 0.0, None, 1024, estep_dtype=jnp.float32
        ).ll_sum
    )

    dot_kwargs = {"precision": jax.lax.Precision.HIGHEST} if HAS_JAX else {}
    W_e = W.astype(jnp.float32)
    c_e = c.astype(jnp.float32)
    a_e = alpha.astype(jnp.float32)
    m_e = mu.astype(jnp.float32)
    b_e = beta.astype(jnp.float32)
    r_e = rho.astype(jnp.float32)
    y_e = jnp.dot(W_e, data_f32 - c_e[:, None], **dot_kwargs)
    ldW = float(compute_log_det_W(W))

    use_pallas = False
    try:
        from jamica._pallas_ggd import can_use_pallas_estep, pallas_fused_component_estep

        use_pallas = can_use_pallas_estep(y_e, n_mix, estep="auto")
    except ImportError:
        pallas_fused_component_estep = None

    if use_pallas and pallas_fused_component_estep is not None:
        _, _, sll_comp = pallas_fused_component_estep(
            y_e, a_e, m_e, b_e, r_e, None, return_ll_sum=False
        )
        ref_ll_sum = float(np.sum(np.asarray(sll_comp, dtype=np.float64))) + n_samples * ldW
    else:
        _, _, sll_comp = fused_component_estep(y_e, a_e, m_e, b_e, r_e, None)
        sll_per_sample = jnp.sum(sll_comp, axis=0)
        ref_ll_sum = float(np.sum(np.asarray(sll_per_sample, dtype=np.float64))) + n_samples * ldW

    # Tolerance rationale: smallest pre-fix error observed is 1.16e-3 (80316a6,
    # NumPy multi-model), while a 1-ULP float32 shift in per-sample LL between
    # the separately computed reference and accumulate_stats gave 8.1e-6 on
    # tamia CPU; 1e-4 leaves >10x margin from both.
    assert abs(ll_full - ref_ll_sum) < 1e-4, (
        f"mixed full-batch ll_sum={ll_full!r} differs from float64 sum of per-sample "
        f"float32 source_ll {ref_ll_sum!r} by {abs(ll_full - ref_ll_sum):.3e}"
    )
    assert abs(ll_full - ll_blocked) < 1e-4, (
        f"mixed full-batch ll_sum={ll_full!r} differs from block_size=1024 "
        f"ll_sum={ll_blocked!r} by {abs(ll_full - ll_blocked):.3e}"
    )


@pytest.mark.parametrize("block_size", [None, 200, 10_000])
def test_weighted_data_sum_matches_float64_dot(block_size):
    """_weighted_data_sum accumulates float32 inputs in float64 across block sizes."""
    from jamica.accumulators import _weighted_data_sum
    from jamica.backend import jnp

    rng = np.random.default_rng(29)
    n_comp, n_samples = 6, 8_315
    data_f32 = rng.standard_normal((n_comp, n_samples)).astype(np.float32)
    weights_f32 = (rng.random(n_samples) > 0.2).astype(np.float32)

    ref = np.dot(data_f32.astype(np.float64), weights_f32.astype(np.float64))
    got = _weighted_data_sum(
        jnp.asarray(data_f32),
        jnp.asarray(weights_f32),
        block_size,
        jnp.float64,
    )
    got_np = np.asarray(got)
    assert got_np.dtype == np.float64
    np.testing.assert_allclose(got_np, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("block_size", [None, 65_536])
def test_weighted_data_sum_jax_compiled_temp_memory_bounded(block_size):
    """Compiled JAX temp memory for unblocked _weighted_data_sum stays below half a float64 copy."""
    from jamica.accumulators import _weighted_data_sum
    from jamica.backend import HAS_JAX, jax, jnp

    if not HAS_JAX:
        pytest.skip("reads XLA compiled memory analysis, which only the JAX backend has")

    n_comp, n_samples = 32, 65_536
    x = jnp.zeros((n_comp, n_samples), dtype=jnp.float32)
    w = jnp.ones((n_samples,), dtype=jnp.float32)
    full_f64_bytes = n_comp * n_samples * 8

    compiled = (
        jax.jit(lambda a, b: _weighted_data_sum(a, b, block_size, jnp.float64))
        .lower(x, w)
        .compile()
    )
    temp_bytes = compiled.memory_analysis().temp_size_in_bytes
    assert temp_bytes < full_f64_bytes // 2, (
        f"compiled temp {temp_bytes} B >= half of full float64 copy ({full_f64_bytes // 2} B)"
    )


def test_weighted_data_sum_preserves_caller_chunk_size_when_chunked():
    """Caller-supplied block_size < n_samples is preserved even when larger than 4,096."""
    from jamica.accumulators import _WEIGHTED_DATA_SUM_BLOCK, _weighted_data_sum
    from jamica.backend import HAS_JAX, jax, jnp

    if not HAS_JAX:
        pytest.skip("reads XLA compiled memory analysis, which only the JAX backend has")
    if jax.default_backend() != "cpu":
        pytest.skip(
            "GPU XLA fuses both 4,096- and 16,384-sample _weighted_data_sum blocks to "
            "the same constant temporary buffer size"
        )

    n_comp, n_samples = 32, 65_536
    caller_block = _WEIGHTED_DATA_SUM_BLOCK * 4  # 16,384 (< n_samples)
    x = jnp.zeros((n_comp, n_samples), dtype=jnp.float32)
    w = jnp.ones((n_samples,), dtype=jnp.float32)

    temp_unblocked = (
        jax.jit(lambda a, b: _weighted_data_sum(a, b, None, jnp.float64))
        .lower(x, w)
        .compile()
        .memory_analysis()
        .temp_size_in_bytes
    )
    temp_caller = (
        jax.jit(lambda a, b: _weighted_data_sum(a, b, caller_block, jnp.float64))
        .lower(x, w)
        .compile()
        .memory_analysis()
        .temp_size_in_bytes
    )
    # Caller's 16,384-sample block is 4x larger than the 4,096 unblocked cap.
    assert temp_caller > 2 * temp_unblocked


def test_weighted_data_sum_numpy_memory_bounded():
    """On NumPy, unblocked _weighted_data_sum avoids a full-size float64 copy."""
    import tracemalloc

    from jamica.accumulators import _weighted_data_sum
    from jamica.backend import HAS_JAX, jnp

    if HAS_JAX:
        pytest.skip("tracemalloc measures Python/NumPy heap allocations directly")

    rng = np.random.default_rng(31)
    n_comp, n_samples = 64, 32_768  # 64 x 32768 -> 16 MiB in float64
    data_f32 = rng.standard_normal((n_comp, n_samples)).astype(np.float32)
    weights_f32 = (rng.random(n_samples) > 0.1).astype(np.float32)
    full_f64_bytes = n_comp * n_samples * 8

    tracemalloc.start()
    try:
        out = _weighted_data_sum(
            jnp.asarray(data_f32),
            jnp.asarray(weights_f32),
            None,
            jnp.float64,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert out.dtype == np.float64
    assert peak_bytes < full_f64_bytes // 2, (
        f"peak allocation {peak_bytes} B too close to full float64 copy ({full_f64_bytes} B)"
    )


def test_mixed_estep_matmuls_preserve_ieee_float32_precision():
    """Mixed-mode E-step matmuls match float64 within IEEE float32 precision (not 10-bit TF32).

    On NVIDIA Ampere/Hopper GPUs, default float32 matmuls truncate inputs to 10-bit TF32
    (~5e-4 relative error on gy_partial). Requesting Precision.HIGHEST keeps relative error
    in the ~1e-6 IEEE float32 regime on both single-model and multi-model accumulators.
    """
    from jamica.accumulators import compute_chunk_stats
    from jamica.backend import jnp
    from jamica.multimodel import compute_chunk_stats_mm

    rng = np.random.default_rng(2026)
    n_comp, n_mix, n_samples = 16, 3, 2048
    # Float32-representable inputs so differences reflect matmul/E-step precision, not input cast.
    data_f32 = rng.standard_normal((n_comp, n_samples)).astype(np.float32)
    W_f32 = (np.eye(n_comp) + 0.05 * rng.standard_normal((n_comp, n_comp))).astype(np.float32)
    alpha_f32 = rng.dirichlet(np.ones(n_mix), size=n_comp).T.astype(np.float32)
    mu_f32 = rng.uniform(-0.3, 0.3, (n_mix, n_comp)).astype(np.float32)
    beta_f32 = rng.uniform(0.7, 1.5, (n_mix, n_comp)).astype(np.float32)
    rho_f32 = rng.uniform(1.2, 1.8, (n_mix, n_comp)).astype(np.float32)

    ref_s = compute_chunk_stats(
        jnp.asarray(data_f32, dtype=jnp.float64),
        jnp.asarray(W_f32, dtype=jnp.float64),
        jnp.asarray(alpha_f32, dtype=jnp.float64),
        jnp.asarray(mu_f32, dtype=jnp.float64),
        jnp.asarray(beta_f32, dtype=jnp.float64),
        jnp.asarray(rho_f32, dtype=jnp.float64),
        0.0,
    )
    got_s = compute_chunk_stats(
        jnp.asarray(data_f32, dtype=jnp.float32),
        jnp.asarray(W_f32, dtype=jnp.float32),
        jnp.asarray(alpha_f32, dtype=jnp.float32),
        jnp.asarray(mu_f32, dtype=jnp.float32),
        jnp.asarray(beta_f32, dtype=jnp.float32),
        jnp.asarray(rho_f32, dtype=jnp.float32),
        0.0,
        acc_dtype=jnp.float64,
    )
    rel_gy_single = float(
        np.linalg.norm(np.asarray(got_s.gy_partial) - np.asarray(ref_s.gy_partial))
        / np.linalg.norm(np.asarray(ref_s.gy_partial))
    )
    assert rel_gy_single < 2e-5, f"single-model gy_partial rel error {rel_gy_single:.3e} >= 2e-5"

    # Multi-model (M=2)
    n_models = 2
    W_mm = np.stack(
        [W_f32, (np.eye(n_comp) + 0.05 * rng.standard_normal((n_comp, n_comp))).astype(np.float32)]
    )
    c_mm = rng.uniform(-0.1, 0.1, (n_models, n_comp)).astype(np.float32)
    alpha_mm = np.stack([alpha_f32, alpha_f32])
    mu_mm = np.stack([mu_f32, -mu_f32])
    beta_mm = np.stack([beta_f32, beta_f32])
    rho_mm = np.stack([rho_f32, rho_f32])
    gm_mm = np.array([0.5, 0.5], dtype=np.float32)

    ref_mm = compute_chunk_stats_mm(
        jnp.asarray(data_f32, dtype=jnp.float64),
        jnp.asarray(W_mm, dtype=jnp.float64),
        jnp.asarray(c_mm, dtype=jnp.float64),
        jnp.asarray(alpha_mm, dtype=jnp.float64),
        jnp.asarray(mu_mm, dtype=jnp.float64),
        jnp.asarray(beta_mm, dtype=jnp.float64),
        jnp.asarray(rho_mm, dtype=jnp.float64),
        jnp.asarray(gm_mm, dtype=jnp.float64),
        0.0,
    )
    got_mm = compute_chunk_stats_mm(
        jnp.asarray(data_f32, dtype=jnp.float32),
        jnp.asarray(W_mm, dtype=jnp.float32),
        jnp.asarray(c_mm, dtype=jnp.float32),
        jnp.asarray(alpha_mm, dtype=jnp.float32),
        jnp.asarray(mu_mm, dtype=jnp.float32),
        jnp.asarray(beta_mm, dtype=jnp.float32),
        jnp.asarray(rho_mm, dtype=jnp.float32),
        jnp.asarray(gm_mm, dtype=jnp.float32),
        0.0,
        acc_dtype=jnp.float64,
    )
    rel_gy_mm = float(
        np.linalg.norm(np.asarray(got_mm.gy_partial) - np.asarray(ref_mm.gy_partial))
        / np.linalg.norm(np.asarray(ref_mm.gy_partial))
    )
    assert rel_gy_mm < 2e-5, f"multimodel gy_partial rel error {rel_gy_mm:.3e} >= 2e-5"


@pytest.mark.gpu
def test_gpu_mixed_fit_avoids_tf32_early_minlrate_stop():
    """GPU mixed-mode fit avoids premature TF32 minlrate stop and LL drop.

    Reproduces the 6 x 5,000 seed-100 +-2^-24 shifted toy case from H100 job
    8348495:
      - default GPU TF32: stopped at 293 iterations, final LL = -1.458758
      - full IEEE float32 (Precision.HIGHEST): ran 903 iterations, final LL = -1.457622
    """
    from jamica import Amica, AmicaConfig
    from jamica.backend import HAS_JAX, jax

    if not HAS_JAX or jax.default_backend() != "gpu":
        pytest.skip("requires active JAX GPU backend")

    rng = np.random.default_rng(3)
    X_base = rng.standard_normal((6, 6)) @ rng.laplace(size=(6, 5000))
    shift = np.random.default_rng(100).choice(np.array([-1.0, 1.0]), size=X_base.shape)
    X = X_base * (1.0 + shift * (2.0**-24))

    cfg = AmicaConfig(max_iter=2000, chunk_size=None, dtype="mixed")
    res = Amica(cfg, random_state=0).fit(X)
    final_ll = float(res.log_likelihood[-1])

    # Measured on H100 MIG 3g.40gb in job 8410630 (6 x 5,000 toy shifts, estep="auto"
    # and "fused"): branch (IEEE float32) ended at -1.45764 to -1.45758 (897-995 iters)
    # and main (TF32) at -1.45876 to -1.45842 (and -1.45833 in Part C); -1.4580 lies
    # between the two groups with >= 3.6e-4 margin on the branch side and >= 4.2e-4 on
    # the Part B main side (3.3e-4 in Part C).
    assert res.n_iter >= 600, f"expected >= 600 iterations (non-TF32 ~900+), got {res.n_iter}"
    assert final_ll > -1.4580, f"expected final LL > -1.4580 (non-TF32 ~-1.4576), got {final_ll}"
