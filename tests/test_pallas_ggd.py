"""Tests for the optional Pallas/Triton register-resident GGD E-step kernel."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from jamica import _pallas_ggd as pallas_mod
from jamica._ggd import fused_component_estep
from jamica._pallas_ggd import (
    HAS_PALLAS,
    pallas_fused_component_estep,
)
from jamica.backend import HAS_JAX, jax, jnp

requires_pallas = pytest.mark.skipif(
    not (HAS_JAX and HAS_PALLAS),
    reason="requires JAX with jax.experimental.pallas",
)


def _make_ggd_inputs(
    n_comp: int,
    n_mix: int,
    n_samples: int,
    dtype,
    *,
    rho_mode: str = "general",
    use_sw: bool = False,
    seed: int = 123,
):
    rng = np.random.default_rng(seed)
    y_np = rng.standard_normal((n_comp, n_samples))
    y_np[0, 0] = 0.0  # exercise exact zero-activation guard
    y = jnp.asarray(y_np, dtype=dtype)
    alpha = jnp.asarray(rng.dirichlet(np.ones(n_mix), size=n_comp).T, dtype=dtype)
    mu = jnp.asarray(rng.uniform(-0.5, 0.5, (n_mix, n_comp)), dtype=dtype)
    beta = jnp.asarray(rng.uniform(0.5, 2.0, (n_mix, n_comp)), dtype=dtype)
    if rho_mode == "laplace":
        rho = jnp.ones((n_mix, n_comp), dtype=dtype)
    elif rho_mode == "gaussian":
        rho = jnp.full((n_mix, n_comp), 2.0, dtype=dtype)
    else:
        rho_np = rng.uniform(1.0, 2.0, (n_mix, n_comp))
        rho_np[0, 0] = 1.0  # exercise rho == 1 guard in general branch
        rho = jnp.asarray(rho_np, dtype=dtype)
    sw = (
        jnp.asarray(
            rng.uniform(0.0, 1.0, (n_samples,)) * (rng.random(n_samples) > 0.15), dtype=dtype
        )
        if use_sw
        else None
    )
    return y, alpha, mu, beta, rho, sw


@requires_pallas
def test_cpu_fit_estep_auto_never_calls_pallas_kernel(monkeypatch, make_mixed_sources, cpu_device):
    """Amica.fit with estep='auto' on CPU never dispatches to the GPU Pallas kernel."""
    from jamica import Amica, AmicaConfig, accumulators

    X = make_mixed_sources(n_comp=4, n_samples=600, seed=13)
    orig = accumulators.pallas_fused_component_estep
    calls = {"count": 0}

    def _spy(*args, **kwargs):
        calls["count"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(accumulators, "pallas_fused_component_estep", _spy)
    jax.clear_caches()
    try:
        with jax.default_device(cpu_device):
            Amica(
                AmicaConfig(max_iter=3, do_newton=False, chunk_size=None, estep="auto"),
                random_state=0,
            ).fit(X)
    finally:
        jax.clear_caches()
    assert calls["count"] == 0


@requires_pallas
@pytest.mark.parametrize("dtype", ["float64", "mixed"])
@pytest.mark.parametrize("chunk_size", [None, 400])
def test_estep_auto_and_fused_bit_identical_on_cpu(dtype, chunk_size, cpu_device):
    """On CPU, estep='auto' and estep='fused' produce bit-identical fits."""
    from jamica import Amica, AmicaConfig

    rng = np.random.default_rng(17)
    X = rng.standard_normal((4, 4)) @ rng.laplace(size=(4, 1000))
    cfg_auto = AmicaConfig(
        max_iter=25,
        newt_start=12,
        dtype=dtype,
        chunk_size=chunk_size,
        estep="auto",
        use_min_dll=False,
        use_grad_norm=False,
    )
    cfg_fused = AmicaConfig(
        max_iter=25,
        newt_start=12,
        dtype=dtype,
        chunk_size=chunk_size,
        estep="fused",
        use_min_dll=False,
        use_grad_norm=False,
    )
    with jax.default_device(cpu_device):
        res_auto = Amica(cfg_auto, random_state=0).fit(X)
        res_fused = Amica(cfg_fused, random_state=0).fit(X)

    assert res_auto.n_iter == res_fused.n_iter == 25
    assert res_auto.converged == res_fused.converged
    assert np.array_equal(res_auto.log_likelihood, res_fused.log_likelihood)
    assert np.array_equal(res_auto.unmixing_matrix_white_, res_fused.unmixing_matrix_white_)
    assert np.array_equal(res_auto.mixing_matrix_white_, res_fused.mixing_matrix_white_)


def test_pallas_estep_validates_arguments(monkeypatch):
    """Invalid rho_mode, non-power-of-two tile_b, or missing Pallas fail loudly."""
    y, alpha, mu, beta, rho, _ = _make_ggd_inputs(2, 2, 32, jnp.float64)

    with pytest.raises(ValueError, match="Unknown rho_mode"):
        pallas_fused_component_estep(y, alpha, mu, beta, rho, rho_mode="invalid", interpret=True)

    with pytest.raises(ValueError, match="positive power of two"):
        pallas_fused_component_estep(y, alpha, mu, beta, rho, tile_b=100, interpret=True)

    with pytest.raises(ValueError, match="positive power of two"):
        pallas_fused_component_estep(y, alpha, mu, beta, rho, tile_b=0, interpret=True)

    monkeypatch.setattr(pallas_mod, "HAS_PALLAS", False)
    with pytest.raises(RuntimeError, match="pallas is not available"):
        pallas_fused_component_estep(y, alpha, mu, beta, rho, interpret=True)


@requires_pallas
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("rho_mode", ["general", "laplace", "gaussian"])
@pytest.mark.parametrize("n_mix", [1, 3])
@pytest.mark.parametrize("use_sw", [False, True])
@pytest.mark.parametrize(("compute_rho", "compute_newton"), [(True, True), (False, False)])
def test_pallas_estep_matches_fused_reference(
    dtype, rho_mode, n_mix, use_sw, compute_rho, compute_newton
):
    """Tiled Pallas E-step (with non-divisible remainder tail) matches fused_component_estep."""
    y, alpha, mu, beta, rho, sw = _make_ggd_inputs(
        n_comp=4, n_mix=n_mix, n_samples=600, dtype=dtype, rho_mode=rho_mode, use_sw=use_sw
    )
    ref_stats, ref_g, ref_sll = fused_component_estep(
        y,
        alpha,
        mu,
        beta,
        rho,
        sw,
        rho_mode=rho_mode,
        compute_rho=compute_rho,
        compute_newton=compute_newton,
    )
    got_stats, got_g, got_sll = pallas_fused_component_estep(
        y,
        alpha,
        mu,
        beta,
        rho,
        sw,
        rho_mode=rho_mode,
        compute_rho=compute_rho,
        compute_newton=compute_newton,
        tile_b=256,
        interpret=True,
    )

    tol = 1e-12 if dtype == jnp.float64 else 1e-5
    np.testing.assert_allclose(np.asarray(got_g), np.asarray(ref_g), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(got_sll), np.asarray(ref_sll), rtol=tol, atol=tol)
    for k, (got_s, ref_s) in enumerate(zip(got_stats, ref_stats, strict=True)):
        np.testing.assert_allclose(
            np.asarray(got_s),
            np.asarray(ref_s),
            rtol=tol,
            atol=tol,
            err_msg=f"stat {k} mismatch",
        )
    if not compute_rho:
        assert np.array_equal(np.asarray(got_stats[4]), np.zeros((n_mix, 4)))
    if not compute_newton:
        assert np.array_equal(np.asarray(got_stats[5]), np.zeros((n_mix, 4)))
        assert np.array_equal(np.asarray(got_stats[6]), np.zeros((n_mix, 4)))


@requires_pallas
@pytest.mark.parametrize("n_samples", [100, 256, 257, 432])
@pytest.mark.parametrize("rho_mode", ["general", "laplace", "gaussian"])
@pytest.mark.parametrize("use_sw", [False, True])
def test_pallas_estep_remainder_shapes_match_fused(n_samples, rho_mode, use_sw):
    """Remainder handling (<256, exact 256, +1, +176) matches fused_component_estep on CPU."""
    y, alpha, mu, beta, rho, sw = _make_ggd_inputs(
        n_comp=3, n_mix=2, n_samples=n_samples, dtype=jnp.float64, rho_mode=rho_mode, use_sw=use_sw
    )
    ref_stats, ref_g, ref_sll = fused_component_estep(
        y, alpha, mu, beta, rho, sw, rho_mode=rho_mode
    )
    for return_ll_sum in (False, True):
        got_stats, got_g, got_sll = pallas_fused_component_estep(
            y,
            alpha,
            mu,
            beta,
            rho,
            sw,
            rho_mode=rho_mode,
            tile_b=256,
            return_ll_sum=return_ll_sum,
            interpret=True,
        )
        np.testing.assert_allclose(np.asarray(got_g), np.asarray(ref_g), rtol=1e-12, atol=1e-12)
        for got_s, ref_s in zip(got_stats, ref_stats, strict=True):
            np.testing.assert_allclose(np.asarray(got_s), np.asarray(ref_s), rtol=1e-12, atol=1e-12)
        if return_ll_sum:
            ref_ll = jnp.sum(ref_sll, axis=0)
            ref_sum = jnp.sum(ref_ll if sw is None else sw * ref_ll)
            np.testing.assert_allclose(
                np.asarray(got_sll), np.asarray(ref_sum), rtol=1e-12, atol=1e-12
            )
        else:
            np.testing.assert_allclose(
                np.asarray(got_sll), np.asarray(ref_sll), rtol=1e-12, atol=1e-12
            )


@pytest.mark.gpu
@requires_pallas
@pytest.mark.parametrize("n_samples", [100, 256, 257, 432])
@pytest.mark.parametrize("rho_mode", ["general", "laplace", "gaussian"])
@pytest.mark.parametrize("use_sw", [False, True])
def test_gpu_pallas_remainder_shapes_match_fused(n_samples, rho_mode, use_sw):
    """Compiled GPU kernel matches fused_component_estep across <256, 256, +1, and +176 shapes."""
    if jax.default_backend() != "gpu":
        pytest.skip("requires active JAX GPU backend")

    y, alpha, mu, beta, rho, sw = _make_ggd_inputs(
        n_comp=4, n_mix=3, n_samples=n_samples, dtype=jnp.float64, rho_mode=rho_mode, use_sw=use_sw
    )
    ref_stats, ref_g, ref_sll = fused_component_estep(
        y, alpha, mu, beta, rho, sw, rho_mode=rho_mode
    )
    for return_ll_sum in (False, True):
        got_stats, got_g, got_sll = jax.jit(
            lambda y_, a_, m_, b_, r_, sw_, _ret=return_ll_sum: pallas_fused_component_estep(
                y_,
                a_,
                m_,
                b_,
                r_,
                sw_,
                rho_mode=rho_mode,
                tile_b=256,
                return_ll_sum=_ret,
                interpret=False,
            )
        )(y, alpha, mu, beta, rho, sw)
        np.testing.assert_allclose(np.asarray(got_g), np.asarray(ref_g), rtol=1e-12, atol=1e-12)
        for got_s, ref_s in zip(got_stats, ref_stats, strict=True):
            np.testing.assert_allclose(np.asarray(got_s), np.asarray(ref_s), rtol=1e-12, atol=1e-12)
        if return_ll_sum:
            ref_ll = jnp.sum(ref_sll, axis=0)
            ref_sum = jnp.sum(ref_ll if sw is None else sw * ref_ll)
            np.testing.assert_allclose(
                np.asarray(got_sll), np.asarray(ref_sum), rtol=1e-12, atol=1e-12
            )
        else:
            np.testing.assert_allclose(
                np.asarray(got_sll), np.asarray(ref_sll), rtol=1e-12, atol=1e-12
            )


@requires_pallas
@pytest.mark.parametrize("use_sw", [False, True])
def test_pallas_estep_return_ll_sum_mixed_float64_accumulation(use_sw):
    """return_ll_sum=True with ll_acc_dtype=float64 matches compute_chunk_stats mixed precision."""
    from jamica.accumulators import compute_chunk_stats
    from jamica.likelihood import compute_log_det_W

    rng = np.random.default_rng(77)
    n_comp, n_mix, n_samples = 4, 3, 600
    data_f32 = jnp.asarray(rng.standard_normal((n_comp, n_samples)), dtype=jnp.float32)
    W_f32 = jnp.asarray(np.eye(n_comp) + 0.05 * rng.standard_normal((n_comp, n_comp)), jnp.float32)
    _, alpha, mu, beta, rho, sw = _make_ggd_inputs(
        n_comp=n_comp, n_mix=n_mix, n_samples=n_samples, dtype=jnp.float32, use_sw=use_sw
    )

    ref = compute_chunk_stats(data_f32, W_f32, alpha, mu, beta, rho, 0.0, sw, acc_dtype=jnp.float64)
    # Match compute_chunk_stats's Precision.HIGHEST on float32 matmuls so GPUs
    # that default to 10-bit TF32 (Ampere/Hopper) use full IEEE float32 here too.
    y = jnp.dot(W_f32, data_f32, precision=jax.lax.Precision.HIGHEST)
    stats7, g, source_ll_sum = pallas_fused_component_estep(
        y,
        alpha,
        mu,
        beta,
        rho,
        sw,
        tile_b=256,
        return_ll_sum=True,
        ll_acc_dtype=jnp.float64,
        interpret=True,
    )

    assert source_ll_sum.dtype == jnp.float64
    n_eff = (
        jnp.asarray(n_samples, dtype=jnp.float64) if sw is None else jnp.sum(sw.astype(jnp.float64))
    )
    ll_sum = source_ll_sum + n_eff * compute_log_det_W(W_f32)
    np.testing.assert_allclose(np.asarray(ll_sum), np.asarray(ref.ll_sum), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(jnp.dot(g, y.T, precision=jax.lax.Precision.HIGHEST)),
        np.asarray(ref.gy_partial),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(stats7[0]), np.asarray(ref.resp_sum), rtol=1e-5, atol=1e-5
    )


@requires_pallas
@pytest.mark.parametrize(("dtype", "acc_dtype"), [(jnp.float64, None), (jnp.float32, jnp.float64)])
@pytest.mark.parametrize("use_sw", [False, True])
def test_compute_chunk_stats_pallas_dispatch_matches_default(monkeypatch, dtype, acc_dtype, use_sw):
    """compute_chunk_stats dispatches to Pallas under estep='auto' on GPU, never under 'fused'."""
    from jamica import accumulators
    from jamica.accumulators import ChunkStats, compute_chunk_stats

    rng = np.random.default_rng(91)
    n_comp, n_mix, n_samples = 5, 3, 600
    data_chunk = jnp.asarray(rng.standard_normal((n_comp, n_samples)), dtype=dtype)
    W = jnp.asarray(np.eye(n_comp) + 0.05 * rng.standard_normal((n_comp, n_comp)), dtype=dtype)
    _, alpha, mu, beta, rho, sw = _make_ggd_inputs(
        n_comp=n_comp, n_mix=n_mix, n_samples=n_samples, dtype=dtype, use_sw=use_sw
    )

    called = {"count": 0}

    def _pallas_interpret(*args, **kwargs):
        called["count"] += 1
        return partial(pallas_fused_component_estep, interpret=True)(*args, **kwargs)

    jax.clear_caches()
    try:
        monkeypatch.setattr(accumulators, "array_is_on_gpu", lambda _arr: True)
        monkeypatch.setattr(pallas_mod, "array_is_on_gpu", lambda _arr: True)
        # Interpret mode does not require Triton; enable eligibility on platforms
        # without jaxlib.triton (e.g. Windows CPU runners).
        monkeypatch.setattr(pallas_mod, "HAS_PALLAS_TRITON", True)
        monkeypatch.setattr(accumulators, "pallas_fused_component_estep", _pallas_interpret)
        ref = compute_chunk_stats(
            data_chunk, W, alpha, mu, beta, rho, 0.25, sw, acc_dtype=acc_dtype, estep="fused"
        )
        assert called["count"] == 0

        got = compute_chunk_stats(
            data_chunk, W, alpha, mu, beta, rho, 0.25, sw, acc_dtype=acc_dtype, estep="auto"
        )
    finally:
        jax.clear_caches()

    assert called["count"] == 1
    tol = 1e-12 if dtype == jnp.float64 else 1e-5
    for field in ChunkStats._fields:
        np.testing.assert_allclose(
            np.asarray(getattr(got, field)),
            np.asarray(getattr(ref, field)),
            rtol=tol,
            atol=tol,
            err_msg=f"Pallas dispatch mismatch in ChunkStats.{field}",
        )


@pytest.mark.gpu
@requires_pallas
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("rho_mode", ["general", "laplace", "gaussian"])
@pytest.mark.parametrize("n_mix", [1, 3, 8])
@pytest.mark.parametrize("use_sw", [False, True])
@pytest.mark.parametrize("return_ll_sum", [False, True])
@pytest.mark.parametrize(("compute_rho", "compute_newton"), [(True, True), (False, False)])
def test_gpu_pallas_compiled_matches_fused_reference(
    dtype, rho_mode, n_mix, use_sw, return_ll_sum, compute_rho, compute_newton
):
    """Compiled Pallas/Triton kernel on GPU (interpret=False) matches fused_component_estep."""
    if jax.default_backend() != "gpu":
        pytest.skip("requires active JAX GPU backend")

    y, alpha, mu, beta, rho, sw = _make_ggd_inputs(
        n_comp=6, n_mix=n_mix, n_samples=600, dtype=dtype, rho_mode=rho_mode, use_sw=use_sw
    )
    ll_acc_dtype = jnp.float64 if (dtype == jnp.float32 and return_ll_sum) else None

    ref_stats, ref_g, ref_sll = fused_component_estep(
        y,
        alpha,
        mu,
        beta,
        rho,
        sw,
        rho_mode=rho_mode,
        compute_rho=compute_rho,
        compute_newton=compute_newton,
    )
    got_stats, got_g, got_sll = jax.jit(
        lambda y_, a_, m_, b_, r_, sw_: pallas_fused_component_estep(
            y_,
            a_,
            m_,
            b_,
            r_,
            sw_,
            rho_mode=rho_mode,
            compute_rho=compute_rho,
            compute_newton=compute_newton,
            tile_b=256,
            return_ll_sum=return_ll_sum,
            ll_acc_dtype=ll_acc_dtype,
            interpret=False,
        )
    )(y, alpha, mu, beta, rho, sw)

    tol = 1e-12 if dtype == jnp.float64 else 1e-5
    np.testing.assert_allclose(np.asarray(got_g), np.asarray(ref_g), rtol=tol, atol=tol)
    for k, (got_s, ref_s) in enumerate(zip(got_stats, ref_stats, strict=True)):
        np.testing.assert_allclose(
            np.asarray(got_s), np.asarray(ref_s), rtol=tol, atol=tol, err_msg=f"stat {k}"
        )
    if not compute_rho:
        assert np.array_equal(np.asarray(got_stats[4]), np.zeros((n_mix, 6)))
    if not compute_newton:
        assert np.array_equal(np.asarray(got_stats[5]), np.zeros((n_mix, 6)))
        assert np.array_equal(np.asarray(got_stats[6]), np.zeros((n_mix, 6)))
    if return_ll_sum:
        ref_ll = jnp.sum(ref_sll, axis=0)
        if sw is not None:
            ref_ll = sw * ref_ll
        if ll_acc_dtype is not None:
            ref_ll = ref_ll.astype(ll_acc_dtype)
        ref_sum = jnp.sum(ref_ll)
        np.testing.assert_allclose(np.asarray(got_sll), np.asarray(ref_sum), rtol=tol, atol=tol)
    else:
        np.testing.assert_allclose(np.asarray(got_sll), np.asarray(ref_sll), rtol=tol, atol=tol)


@pytest.mark.gpu
@requires_pallas
@pytest.mark.parametrize("dtype_mode", ["float64", "mixed"])
@pytest.mark.parametrize("block_size", [None, 512])
@pytest.mark.parametrize("n_mix", [1, 3, 8])
def test_gpu_pallas_compiled_accumulate_stats_matches_xla(dtype_mode, block_size, n_mix):
    """Compiled GPU accumulate_stats matches XLA across block_size, n_mix, and precision."""
    if jax.default_backend() != "gpu":
        pytest.skip("requires active JAX GPU backend")

    from jamica.accumulators import ChunkStats, accumulate_stats

    rng = np.random.default_rng(101)
    n_comp, n_samples = 6, 1200  # non-multiple of tile_b=256 and block_size=512
    data = rng.standard_normal((n_comp, n_samples))
    c = rng.standard_normal(n_comp) * 0.05
    W = np.eye(n_comp) + 0.05 * rng.standard_normal((n_comp, n_comp))
    alpha = rng.dirichlet(np.ones(n_mix), size=n_comp).T
    mu = rng.uniform(-0.5, 0.5, (n_mix, n_comp))
    beta = rng.uniform(0.5, 2.0, (n_mix, n_comp))
    rho = rng.uniform(1.0, 2.0, (n_mix, n_comp))

    estep_dtype = jnp.float32 if dtype_mode == "mixed" else None
    data_in = jnp.asarray(data, dtype=jnp.float32 if dtype_mode == "mixed" else jnp.float64)
    args = (
        data_in,
        jnp.asarray(c, dtype=jnp.float64),
        jnp.asarray(W, dtype=jnp.float64),
        jnp.asarray(alpha, dtype=jnp.float64),
        jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(beta, dtype=jnp.float64),
        jnp.asarray(rho, dtype=jnp.float64),
        0.25,
    )

    ref = accumulate_stats(*args, None, block_size, estep_dtype=estep_dtype, estep="fused")
    got = accumulate_stats(*args, None, block_size, estep_dtype=estep_dtype, estep="auto")

    tol = 1e-12 if dtype_mode == "float64" else 5e-5
    for field in ChunkStats._fields:
        np.testing.assert_allclose(
            np.asarray(getattr(got, field)),
            np.asarray(getattr(ref, field)),
            rtol=tol,
            atol=tol,
            err_msg=f"GPU ChunkStats.{field} mismatch",
        )


@pytest.mark.gpu
@requires_pallas
@pytest.mark.parametrize("dtype", ["float64", "mixed"])
def test_gpu_pallas_compiled_fit_matches_xla(dtype):
    """End-to-end Amica.fit with estep='auto' on GPU agrees with estep='fused' up to rounding."""
    if jax.default_backend() != "gpu":
        pytest.skip("requires active JAX GPU backend")

    from jamica import Amica, AmicaConfig

    rng = np.random.default_rng(3)
    X = rng.standard_normal((6, 6)) @ rng.laplace(size=(6, 5000))
    cfg_xla = AmicaConfig(
        max_iter=30,
        newt_start=15,
        dtype=dtype,
        chunk_size=None,
        estep="fused",
        use_min_dll=False,
        use_grad_norm=False,
    )
    cfg_auto = AmicaConfig(
        max_iter=30,
        newt_start=15,
        dtype=dtype,
        chunk_size=None,
        estep="auto",
        use_min_dll=False,
        use_grad_norm=False,
    )

    res_xla = Amica(cfg_xla, random_state=0).fit(X)
    res_pl = Amica(cfg_auto, random_state=0).fit(X)

    ll_tol = 1e-6 if dtype == "float64" else 5e-4
    w_tol = 1e-4 if dtype == "float64" else 2e-3
    np.testing.assert_allclose(
        res_pl.log_likelihood, res_xla.log_likelihood, rtol=ll_tol, atol=ll_tol
    )
    np.testing.assert_allclose(
        res_pl.unmixing_matrix_white_, res_xla.unmixing_matrix_white_, rtol=w_tol, atol=w_tol
    )


@pytest.mark.gpu
@requires_pallas
def test_gpu_estep_dispatch_policy(monkeypatch, cpu_device):
    """Verify GPU kernel dispatch across estep values, multi-model, classic chunked, and CPU fit."""
    if jax.default_backend() != "gpu":
        pytest.skip("requires active JAX GPU backend")

    from jamica import Amica, AmicaConfig, accumulators

    rng = np.random.default_rng(11)
    X = rng.standard_normal((4, 4)) @ rng.laplace(size=(4, 600))
    orig = accumulators.pallas_fused_component_estep
    calls = {"count": 0}

    def _spy(*args, **kwargs):
        calls["count"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(accumulators, "pallas_fused_component_estep", _spy)

    # 1. estep="fused" never calls the kernel.
    jax.clear_caches()
    calls["count"] = 0
    Amica(
        AmicaConfig(max_iter=3, do_newton=False, chunk_size=None, estep="fused"),
        random_state=0,
    ).fit(X)
    assert calls["count"] == 0

    # 2. estep="auto" calls the kernel for a single-model GPU fit.
    jax.clear_caches()
    calls["count"] = 0
    Amica(
        AmicaConfig(max_iter=3, do_newton=False, chunk_size=None, estep="auto"),
        random_state=0,
    ).fit(X)
    assert calls["count"] >= 1

    # 3. Multi-model fit never calls the kernel.
    jax.clear_caches()
    calls["count"] = 0
    Amica(
        AmicaConfig(num_models=2, max_iter=3, do_newton=False, chunk_size=None, estep="auto"),
        random_state=0,
    ).fit(X)
    assert calls["count"] == 0

    # 4. estep="classic" never calls the kernel (full-batch and chunked _amica_step_chunked).
    for cs in (None, 300):
        jax.clear_caches()
        calls["count"] = 0
        Amica(
            AmicaConfig(max_iter=3, do_newton=False, chunk_size=cs, estep="classic"),
            random_state=0,
        ).fit(X)
        assert calls["count"] == 0

    # 5. A CPU-placed fit on a GPU host never calls or compiles the Triton kernel.
    jax.clear_caches()
    calls["count"] = 0
    with jax.default_device(cpu_device):
        Amica(
            AmicaConfig(max_iter=3, do_newton=False, chunk_size=None, estep="auto"),
            random_state=0,
        ).fit(X)
    assert calls["count"] == 0

    jax.clear_caches()
    calls["count"] = 0
    X_cpu = jax.device_put(X, cpu_device)
    Amica(
        AmicaConfig(max_iter=3, do_newton=False, chunk_size=None, estep="auto"),
        random_state=0,
    ).fit(X_cpu)
    assert calls["count"] == 0

    # 6. Eligibility boundaries: num_mix_comps=8 uses the kernel, 9 does not.
    jax.clear_caches()
    calls["count"] = 0
    Amica(
        AmicaConfig(num_mix_comps=8, max_iter=3, do_newton=False, chunk_size=None, estep="auto"),
        random_state=0,
    ).fit(X)
    assert calls["count"] >= 1

    jax.clear_caches()
    calls["count"] = 0
    Amica(
        AmicaConfig(num_mix_comps=9, max_iter=3, do_newton=False, chunk_size=None, estep="auto"),
        random_state=0,
    ).fit(X)
    assert calls["count"] == 0

    # 7. Fewer than 256 samples falls back to the XLA fused E-step.
    jax.clear_caches()
    calls["count"] = 0
    Amica(
        AmicaConfig(max_iter=3, do_newton=False, chunk_size=None, estep="auto"),
        random_state=0,
    ).fit(X[:, :255])
    assert calls["count"] == 0

    jax.clear_caches()


def test_fit_auto_chunk_size_gpu_pallas_contract(monkeypatch, make_mixed_sources):
    """Amica.fit with chunk_size='auto' resolves full-batch vs chunked per Pallas eligibility."""
    import jamica.solver as solver_mod
    from jamica import Amica, AmicaConfig

    n_comp, n_samples = 8, 1000
    X = make_mixed_sources(n_comp=n_comp, n_samples=n_samples, seed=19)

    # 1 MiB budget sits strictly between the Pallas (~328 KiB) and XLA (~2.25 MiB)
    # footprints for (8 components, 1000 samples, n_mix=3, float64).
    budget_bytes = 1024 * 1024
    monkeypatch.setattr(solver_mod, "array_is_on_gpu", lambda _arr: True)
    monkeypatch.setattr(
        solver_mod, "_gpu_memory_budget_bytes", lambda _frac, **_kw: float(budget_bytes)
    )

    xla_bps_3 = (1 + 2 * n_comp + 11 * n_comp * 3) * 8
    xla_chunk_3 = budget_bytes // xla_bps_3  # 466

    if not HAS_JAX:
        # On the NumPy backend, Pallas is never eligible so auto-chunking stays chunked.
        model = Amica(
            AmicaConfig(max_iter=2, do_newton=False, chunk_size="auto", estep="auto"),
            random_state=0,
        )
        model.fit(X)
        assert model.effective_chunk_size_ == xla_chunk_3
        return

    monkeypatch.setattr(pallas_mod, "HAS_PALLAS", True)
    monkeypatch.setattr(pallas_mod, "HAS_PALLAS_TRITON", True)

    # Eligible single-model fits (n_mix=3 and upper boundary n_mix=8) select full-batch (None).
    for n_mix in (3, 8):
        m_auto = Amica(
            AmicaConfig(
                num_mix_comps=n_mix, max_iter=2, do_newton=False, chunk_size="auto", estep="auto"
            ),
            random_state=0,
        )
        m_auto.fit(X)
        assert m_auto.effective_chunk_size_ is None

    # estep="fused" and estep="classic" keep the XLA chunk size.
    for estep_mode in ("fused", "classic"):
        m_xla = Amica(
            AmicaConfig(max_iter=2, do_newton=False, chunk_size="auto", estep=estep_mode),
            random_state=0,
        )
        m_xla.fit(X)
        assert m_xla.effective_chunk_size_ == xla_chunk_3

    # Multi-model and num_mix_comps > 8 keep the XLA chunk size.
    m_mm = Amica(
        AmicaConfig(num_models=2, max_iter=2, do_newton=False, chunk_size="auto", estep="auto"),
        random_state=0,
    )
    m_mm.fit(X)
    xla_bps_mm = (1 + 2 * n_comp + 11 * n_comp * 6) * 8
    assert m_mm.effective_chunk_size_ == budget_bytes // xla_bps_mm

    m_mix9 = Amica(
        AmicaConfig(num_mix_comps=9, max_iter=2, do_newton=False, chunk_size="auto", estep="auto"),
        random_state=0,
    )
    m_mix9.fit(X)
    xla_bps_9 = (1 + 2 * n_comp + 11 * n_comp * 9) * 8
    assert m_mix9.effective_chunk_size_ == budget_bytes // xla_bps_9

    # Without Triton support (e.g. Windows), estep="auto" falls back to the XLA chunk size.
    monkeypatch.setattr(pallas_mod, "HAS_PALLAS_TRITON", False)
    m_no_triton = Amica(
        AmicaConfig(max_iter=2, do_newton=False, chunk_size="auto", estep="auto"),
        random_state=0,
    )
    m_no_triton.fit(X)
    assert m_no_triton.effective_chunk_size_ == xla_chunk_3


def test_fit_auto_chunk_size_gpu_pallas_chunking_and_tile_fallbacks(
    monkeypatch, make_mixed_sources
):
    """Long recordings still chunk under Pallas; sub-tile budgets and shapes fall back to XLA."""
    import jamica.solver as solver_mod
    from jamica import Amica, AmicaConfig

    n_comp, n_samples_long = 8, 2000
    X_long = make_mixed_sources(n_comp=n_comp, n_samples=n_samples_long, seed=23)

    pallas_bps = (1 + solver_mod._PALLAS_GPU_BUFFER_MULT * n_comp) * 8
    xla_bps_3 = (1 + 2 * n_comp + 11 * n_comp * 3) * 8

    monkeypatch.setattr(solver_mod, "array_is_on_gpu", lambda _arr: True)
    if HAS_JAX:
        monkeypatch.setattr(pallas_mod, "HAS_PALLAS", True)
        monkeypatch.setattr(pallas_mod, "HAS_PALLAS_TRITON", True)

    # 1. Recording exceeding the Pallas hot-buffer budget still chunks cleanly into
    #    blocks >= _PALLAS_TILE_B while staying strictly larger than XLA's chunk.
    budget_chunked = 500 * pallas_bps  # 500 samples under Pallas, 72 under XLA
    monkeypatch.setattr(
        solver_mod, "_gpu_memory_budget_bytes", lambda _frac, **_kw: float(budget_chunked)
    )

    m_pallas = Amica(
        AmicaConfig(max_iter=2, do_newton=False, chunk_size="auto", estep="auto"),
        random_state=0,
    )
    m_pallas.fit(X_long)

    m_xla = Amica(
        AmicaConfig(max_iter=2, do_newton=False, chunk_size="auto", estep="fused"),
        random_state=0,
    )
    m_xla.fit(X_long)

    expected_xla_chunk = budget_chunked // xla_bps_3
    assert m_xla.effective_chunk_size_ == expected_xla_chunk
    if not HAS_JAX:
        assert m_pallas.effective_chunk_size_ == expected_xla_chunk
        return

    expected_pallas_chunk = budget_chunked // pallas_bps
    assert m_pallas.effective_chunk_size_ == expected_pallas_chunk
    assert pallas_mod._PALLAS_TILE_B <= m_pallas.effective_chunk_size_ < n_samples_long
    assert m_pallas.effective_chunk_size_ > m_xla.effective_chunk_size_

    # 2. Budget too small for one 256-sample Pallas tile falls back to the XLA footprint
    #    because runtime dispatch falls back to XLA below _PALLAS_TILE_B.
    tiny_budget = 65_536  # fits ~199 samples under Pallas (< 256), 29 under XLA
    monkeypatch.setattr(
        solver_mod, "_gpu_memory_budget_bytes", lambda _frac, **_kw: float(tiny_budget)
    )
    m_tiny = Amica(
        AmicaConfig(max_iter=2, do_newton=False, chunk_size="auto", estep="auto"),
        random_state=0,
    )
    m_tiny.fit(X_long)
    assert m_tiny.effective_chunk_size_ == tiny_budget // xla_bps_3

    # 3. Recording shorter than _PALLAS_TILE_B falls back to XLA even when the budget
    #    would fit all samples under the Pallas estimate.
    short_budget = 100_000  # fits 304 >= 255 under Pallas, 44 < 255 under XLA
    monkeypatch.setattr(
        solver_mod, "_gpu_memory_budget_bytes", lambda _frac, **_kw: float(short_budget)
    )
    m_short = Amica(
        AmicaConfig(max_iter=2, do_newton=False, chunk_size="auto", estep="auto"),
        random_state=0,
    )
    m_short.fit(X_long[:, : pallas_mod._PALLAS_TILE_B - 1])
    assert m_short.effective_chunk_size_ == short_budget // xla_bps_3


def test_fit_auto_chunk_size_cpu_unchanged(monkeypatch, make_mixed_sources):
    """CPU chunk_size='auto' keeps cache blocking and XLA sizing regardless of Triton flags."""
    import jamica.solver as solver_mod
    from jamica import Amica, AmicaConfig

    monkeypatch.setattr(solver_mod, "array_is_on_gpu", lambda _arr: False)
    if HAS_JAX:
        monkeypatch.setattr(pallas_mod, "HAS_PALLAS", True)
        monkeypatch.setattr(pallas_mod, "HAS_PALLAS_TRITON", True)

    # Recording longer than _CPU_TARGET_BLOCK stays capped by CPU cache blocking.
    X_long = make_mixed_sources(n_comp=2, n_samples=solver_mod._CPU_TARGET_BLOCK + 4096, seed=37)
    m_auto = Amica(
        AmicaConfig(max_iter=1, do_newton=False, chunk_size="auto", estep="auto"),
        random_state=0,
    )
    m_auto.fit(X_long)
    m_fused = Amica(
        AmicaConfig(max_iter=1, do_newton=False, chunk_size="auto", estep="fused"),
        random_state=0,
    )
    m_fused.fit(X_long)
    assert isinstance(m_auto.effective_chunk_size_, int)
    assert m_auto.effective_chunk_size_ <= solver_mod._CPU_TARGET_BLOCK
    assert m_auto.effective_chunk_size_ == m_fused.effective_chunk_size_

    # Under tight system RAM, CPU estep="auto" uses the XLA estimate (never Pallas).
    psutil = pytest.importorskip("psutil")
    n_comp, n_samples = 8, 1000
    X_tight = make_mixed_sources(n_comp=n_comp, n_samples=n_samples, seed=41)
    budget_bytes = 1024 * 1024
    xla_bps_3 = (1 + 2 * n_comp + 11 * n_comp * 3) * 8

    class _FakeVMem:
        available = 4 * budget_bytes  # memory_fraction=0.25 -> 1 MiB budget

    monkeypatch.setattr(psutil, "virtual_memory", lambda: _FakeVMem())
    m_tight = Amica(
        AmicaConfig(max_iter=2, do_newton=False, chunk_size="auto", estep="auto"),
        random_state=0,
    )
    m_tight.fit(X_tight)
    assert m_tight.effective_chunk_size_ == budget_bytes // xla_bps_3


def test_fit_auto_chunk_size_gpu_pallas_rejection_uses_xla_chunk(monkeypatch, make_mixed_sources):
    """Single-model sample-rejection passes keep the XLA chunk size while E-step uses Pallas."""
    import jamica.solver as solver_mod
    from jamica import Amica, AmicaConfig

    n_comp, n_samples = 8, 1000
    X = make_mixed_sources(n_comp=n_comp, n_samples=n_samples, seed=29)

    budget_bytes = 1024 * 1024
    xla_bps_f64 = (1 + 2 * n_comp + 11 * n_comp * 3) * 8
    xla_chunk_f64 = budget_bytes // xla_bps_f64  # 466

    monkeypatch.setattr(solver_mod, "array_is_on_gpu", lambda _arr: True)
    monkeypatch.setattr(
        solver_mod, "_gpu_memory_budget_bytes", lambda _frac, **_kw: float(budget_bytes)
    )

    orig_loglik = solver_mod._compute_single_sample_loglik
    seen_chunk_sizes: list[int | None] = []

    def _spy_loglik(*args, **kwargs):
        seen_chunk_sizes.append(kwargs.get("chunk_size"))
        return orig_loglik(*args, **kwargs)

    monkeypatch.setattr(solver_mod, "_compute_single_sample_loglik", _spy_loglik)

    if not HAS_JAX:
        m_np = Amica(
            AmicaConfig(
                max_iter=2,
                do_newton=False,
                do_reject=True,
                rejstart=1,
                numrej=1,
                chunk_size="auto",
                estep="auto",
            ),
            random_state=0,
        )
        m_np.fit(X)
        assert m_np.effective_chunk_size_ == xla_chunk_f64
        assert seen_chunk_sizes == [xla_chunk_f64]
        return

    monkeypatch.setattr(pallas_mod, "HAS_PALLAS", True)
    monkeypatch.setattr(pallas_mod, "HAS_PALLAS_TRITON", True)

    # Under float64 and mixed precision, E-step fits full-batch via Pallas while the
    # float64 XLA rejection pass stays chunked to the float64 XLA budget.
    for dtype_mode in ("float64", "mixed"):
        seen_chunk_sizes.clear()
        model = Amica(
            AmicaConfig(
                dtype=dtype_mode,
                max_iter=2,
                do_newton=False,
                do_reject=True,
                rejstart=1,
                numrej=1,
                chunk_size="auto",
                estep="auto",
            ),
            random_state=0,
        )
        model.fit(X)
        assert model.effective_chunk_size_ is None
        assert seen_chunk_sizes == [xla_chunk_f64]
        assert seen_chunk_sizes[0] is not None and seen_chunk_sizes[0] < n_samples

    # Explicit chunk_size (int or None) is forwarded unchanged to the rejection pass.
    for explicit_cs in (300, None):
        seen_chunk_sizes.clear()
        model_exp = Amica(
            AmicaConfig(
                max_iter=2,
                do_newton=False,
                do_reject=True,
                rejstart=1,
                numrej=1,
                chunk_size=explicit_cs,
                estep="auto",
            ),
            random_state=0,
        )
        model_exp.fit(X)
        assert model_exp.effective_chunk_size_ == explicit_cs
        assert seen_chunk_sizes == [explicit_cs]


def test_fit_auto_chunk_size_mixed_fused_rejection_uses_float64_xla_chunk(
    monkeypatch, make_mixed_sources
):
    """Mixed estep='fused' sizes single-model float64 rejection with the float64 XLA estimate."""
    import jamica.solver as solver_mod
    from jamica import Amica, AmicaConfig

    n_comp, n_samples = 8, 1000
    X = make_mixed_sources(n_comp=n_comp, n_samples=n_samples, seed=43)

    budget_bytes = 1024 * 1024
    xla_bps_f32 = (1 + 2 * n_comp + 11 * n_comp * 3) * 4
    xla_bps_f64 = (1 + 2 * n_comp + 11 * n_comp * 3) * 8
    xla_chunk_f32 = budget_bytes // xla_bps_f32  # 932 (< 1000)
    xla_chunk_f64 = budget_bytes // xla_bps_f64  # 466

    monkeypatch.setattr(solver_mod, "array_is_on_gpu", lambda _arr: True)
    monkeypatch.setattr(
        solver_mod, "_gpu_memory_budget_bytes", lambda _frac, **_kw: float(budget_bytes)
    )
    if HAS_JAX:
        monkeypatch.setattr(pallas_mod, "HAS_PALLAS", True)
        monkeypatch.setattr(pallas_mod, "HAS_PALLAS_TRITON", True)

    orig_loglik = solver_mod._compute_single_sample_loglik
    seen_chunk_sizes: list[int | None] = []

    def _spy_loglik(*args, **kwargs):
        seen_chunk_sizes.append(kwargs.get("chunk_size"))
        return orig_loglik(*args, **kwargs)

    monkeypatch.setattr(solver_mod, "_compute_single_sample_loglik", _spy_loglik)

    model = Amica(
        AmicaConfig(
            dtype="mixed",
            max_iter=2,
            do_newton=False,
            do_reject=True,
            rejstart=1,
            numrej=1,
            chunk_size="auto",
            estep="fused",
        ),
        random_state=0,
    )
    model.fit(X)
    assert model.effective_chunk_size_ == xla_chunk_f32
    assert seen_chunk_sizes == [xla_chunk_f64]


def test_fit_auto_chunk_size_mixed_fused_multimodel_passes_use_float64_xla_chunk(
    monkeypatch, make_mixed_sources
):
    """Mixed multi-model fits size both rejection and post-fit posteriors with float64 XLA."""
    import jamica.multimodel as mm_mod
    import jamica.solver as solver_mod
    from jamica import Amica, AmicaConfig

    n_comp, n_samples, n_models = 8, 1000, 2
    X = make_mixed_sources(n_comp=n_comp, n_samples=n_samples, seed=47)

    budget_bytes = 1024 * 1024
    eff_nmix = 3 * n_models
    xla_bps_f32 = (1 + 2 * n_comp + 11 * n_comp * eff_nmix) * 4
    xla_bps_f64 = (1 + 2 * n_comp + 11 * n_comp * eff_nmix) * 8
    xla_chunk_f32 = budget_bytes // xla_bps_f32  # 480 (< 1000)
    xla_chunk_f64 = budget_bytes // xla_bps_f64  # 240

    monkeypatch.setattr(solver_mod, "array_is_on_gpu", lambda _arr: True)
    monkeypatch.setattr(
        solver_mod, "_gpu_memory_budget_bytes", lambda _frac, **_kw: float(budget_bytes)
    )

    orig_mm_loglik = mm_mod.compute_model_sample_loglik
    orig_mm_post = mm_mod.compute_model_posteriors
    seen_reject: list[int | None] = []
    seen_post: list[int | None] = []

    def _spy_mm_loglik(*args, **kwargs):
        seen_reject.append(kwargs.get("chunk_size"))
        return orig_mm_loglik(*args, **kwargs)

    def _spy_mm_post(*args, **kwargs):
        seen_post.append(kwargs.get("chunk_size"))
        return orig_mm_post(*args, **kwargs)

    monkeypatch.setattr(mm_mod, "compute_model_sample_loglik", _spy_mm_loglik)
    monkeypatch.setattr(mm_mod, "compute_model_posteriors", _spy_mm_post)

    model = Amica(
        AmicaConfig(
            dtype="mixed",
            num_models=n_models,
            max_iter=2,
            do_newton=False,
            do_reject=True,
            rejstart=1,
            numrej=1,
            chunk_size="auto",
            estep="fused",
        ),
        random_state=0,
    )
    model.fit(X)
    assert model.effective_chunk_size_ == xla_chunk_f32
    assert seen_reject == [xla_chunk_f64]
    assert seen_post == [xla_chunk_f64]

    # Explicit chunk_size (int or None) is forwarded unchanged to both passes.
    for explicit_cs in (300, None):
        seen_reject.clear()
        seen_post.clear()
        model_exp = Amica(
            AmicaConfig(
                dtype="mixed",
                num_models=n_models,
                max_iter=2,
                do_newton=False,
                do_reject=True,
                rejstart=1,
                numrej=1,
                chunk_size=explicit_cs,
                estep="fused",
            ),
            random_state=0,
        )
        model_exp.fit(X)
        assert model_exp.effective_chunk_size_ == explicit_cs
        assert seen_reject == [explicit_cs]
        assert seen_post == [explicit_cs]


def test_fit_auto_chunk_size_mixed_auto_multimodel_posteriors_use_float64_xla_chunk(
    monkeypatch, make_mixed_sources
):
    """Mixed multi-model fits with do_reject=False still size posteriors with float64 XLA."""
    import jamica.multimodel as mm_mod
    import jamica.solver as solver_mod
    from jamica import Amica, AmicaConfig

    n_comp, n_samples, n_models = 8, 1000, 2
    X = make_mixed_sources(n_comp=n_comp, n_samples=n_samples, seed=53)

    budget_bytes = 1024 * 1024
    eff_nmix = 3 * n_models
    xla_bps_f32 = (1 + 2 * n_comp + 11 * n_comp * eff_nmix) * 4
    xla_bps_f64 = (1 + 2 * n_comp + 11 * n_comp * eff_nmix) * 8
    xla_chunk_f32 = budget_bytes // xla_bps_f32  # 480
    xla_chunk_f64 = budget_bytes // xla_bps_f64  # 240

    monkeypatch.setattr(solver_mod, "array_is_on_gpu", lambda _arr: True)
    monkeypatch.setattr(
        solver_mod, "_gpu_memory_budget_bytes", lambda _frac, **_kw: float(budget_bytes)
    )

    orig_mm_post = mm_mod.compute_model_posteriors
    seen_post: list[int | None] = []

    def _spy_mm_post(*args, **kwargs):
        seen_post.append(kwargs.get("chunk_size"))
        return orig_mm_post(*args, **kwargs)

    monkeypatch.setattr(mm_mod, "compute_model_posteriors", _spy_mm_post)

    model = Amica(
        AmicaConfig(
            dtype="mixed",
            num_models=n_models,
            max_iter=2,
            do_newton=False,
            do_reject=False,
            chunk_size="auto",
            estep="auto",
        ),
        random_state=0,
    )
    model.fit(X)
    assert model.effective_chunk_size_ == xla_chunk_f32
    assert seen_post == [xla_chunk_f64]


def test_fit_auto_chunk_size_cpu_data_on_gpu_host_uses_cpu_blocking(
    monkeypatch, make_mixed_sources
):
    """CPU-placed data on a GPU host uses CPU cache blocking under chunk_size='auto'."""
    import jamica.solver as solver_mod
    from jamica import Amica, AmicaConfig

    # Simulate a GPU host where the global default device is a GPU, while the
    # whitened array actually resides on CPU (array_is_on_gpu(data_white) is False).
    monkeypatch.setattr(solver_mod, "_active_device_is_gpu", lambda: True)
    monkeypatch.setattr(
        solver_mod, "_gpu_memory_budget_bytes", lambda _frac, **_kw: float(4 * 1024**3)
    )
    if HAS_JAX:
        monkeypatch.setattr(pallas_mod, "HAS_PALLAS", True)
        monkeypatch.setattr(pallas_mod, "HAS_PALLAS_TRITON", True)

    X = make_mixed_sources(n_comp=2, n_samples=solver_mod._CPU_TARGET_BLOCK + 4096, seed=59)
    X_cpu = jax.device_put(X, jax.devices("cpu")[0]) if HAS_JAX else X

    model = Amica(
        AmicaConfig(max_iter=1, do_newton=False, chunk_size="auto", estep="auto"),
        random_state=0,
    )
    model.fit(X_cpu)
    assert model.effective_chunk_size_ == solver_mod._CPU_TARGET_BLOCK


def test_fit_auto_chunk_size_queries_target_gpu_memory_stats(monkeypatch, make_mixed_sources):
    """Multi-GPU auto-chunking queries data_white's GPU, with safe fallback to jax.devices()."""
    import jamica.solver as solver_mod
    from jamica import Amica, AmicaConfig

    n_comp, n_samples = 8, 1000
    X = make_mixed_sources(n_comp=n_comp, n_samples=n_samples, seed=61)
    xla_bps = (1 + 2 * n_comp + 11 * n_comp * 3) * 8

    class _FakeDevice:
        def __init__(self, platform: str, stats: dict[str, int] | None):
            self.platform = platform
            self._stats = stats
            self.calls = 0

        def memory_stats(self) -> dict[str, int] | None:
            self.calls += 1
            return self._stats

    # gpu0 has a tight budget (500-sample XLA chunk); gpu1 fits full-batch (2000-sample budget).
    fake_gpu0 = _FakeDevice("cuda", {"bytes_limit": 4 * 500 * xla_bps, "bytes_in_use": 0})
    fake_gpu1 = _FakeDevice("cuda", {"bytes_limit": 4 * 2000 * xla_bps, "bytes_in_use": 0})
    fake_cpu = _FakeDevice("cpu", None)

    devices_box: dict[str, object] = {"fn": lambda: [fake_gpu0, fake_gpu1]}
    orig_jax = solver_mod.jax

    class _JaxDevicesProxy:
        def devices(self):
            fn = devices_box["fn"]
            assert callable(fn)
            return fn()

        def __getattr__(self, name: str):
            return getattr(orig_jax, name)

    monkeypatch.setattr(solver_mod, "jax", _JaxDevicesProxy())
    monkeypatch.setattr(solver_mod, "array_is_on_gpu", lambda _arr: True)

    # 1. Concrete GPU device on data_white queries gpu1 directly, not gpu0.
    monkeypatch.setattr(solver_mod, "_array_gpu_device", lambda _arr: fake_gpu1)
    m_gpu1 = Amica(
        AmicaConfig(max_iter=1, do_newton=False, chunk_size="auto", estep="fused"),
        random_state=0,
    )
    m_gpu1.fit(X)
    assert m_gpu1.effective_chunk_size_ is None
    assert fake_gpu1.calls == 1
    assert fake_gpu0.calls == 0

    # 2. When no concrete GPU device is extracted, falls back to first GPU in jax.devices().
    monkeypatch.setattr(solver_mod, "_array_gpu_device", lambda _arr: None)
    m_fallback = Amica(
        AmicaConfig(max_iter=1, do_newton=False, chunk_size="auto", estep="fused"),
        random_state=0,
    )
    m_fallback.fit(X)
    assert m_fallback.effective_chunk_size_ == 500
    assert fake_gpu0.calls == 1

    # 3. If jax.devices() reports no GPUs or raises, falls back cleanly to system-RAM sizing.
    devices_box["fn"] = lambda: [fake_cpu]
    m_no_gpu = Amica(
        AmicaConfig(max_iter=1, do_newton=False, chunk_size="auto", estep="fused"),
        random_state=0,
    )
    m_no_gpu.fit(X)
    assert m_no_gpu.effective_chunk_size_ is None

    def _raise_devices():
        raise RuntimeError("backend unavailable")

    devices_box["fn"] = _raise_devices
    m_err = Amica(
        AmicaConfig(max_iter=1, do_newton=False, chunk_size="auto", estep="fused"),
        random_state=0,
    )
    m_err.fit(X)
    assert m_err.effective_chunk_size_ is None


def test_array_gpu_device_handles_gpu_non_jax_and_device_errors(monkeypatch):
    """_array_gpu_device extracts single concrete GPU devices and safely returns None otherwise."""
    from types import SimpleNamespace

    import jamica.solver as solver_mod

    class _FakeTracer:
        pass

    class _FakeArray:
        def __init__(self, devices=None, *, raise_on_devices: bool = False):
            self._devices = devices
            self._raise = raise_on_devices

        def devices(self):
            if self._raise:
                raise RuntimeError("devices unavailable")
            return self._devices

    fake_jax = SimpleNamespace(Array=_FakeArray, core=SimpleNamespace(Tracer=_FakeTracer))
    monkeypatch.setattr(solver_mod, "HAS_JAX", True)
    monkeypatch.setattr(solver_mod, "jax", fake_jax)

    class _Dev:
        def __init__(self, platform: str):
            self.platform = platform

    gpu_dev = _Dev("cuda")
    cpu_dev = _Dev("cpu")

    assert solver_mod._array_gpu_device(np.zeros((2, 2))) is None
    assert solver_mod._array_gpu_device(_FakeArray(raise_on_devices=True)) is None
    assert solver_mod._array_gpu_device(_FakeArray({gpu_dev})) is gpu_dev
    assert solver_mod._array_gpu_device(_FakeArray({cpu_dev})) is None


@pytest.mark.gpu
@requires_pallas
def test_gpu_auto_chunk_size_prefers_full_batch_for_pallas():
    """On a real GPU with Pallas/Triton, Amica.fit selects full-batch for estep='auto'."""
    if jax.default_backend() != "gpu" or not pallas_mod.HAS_PALLAS_TRITON:
        pytest.skip("requires active JAX GPU backend with Pallas/Triton")

    import jamica.solver as solver_mod
    from jamica import Amica, AmicaConfig

    gpu_budget = solver_mod._gpu_memory_budget_bytes(0.25)
    if gpu_budget is None or gpu_budget < 2.0 * 1024**3:
        pytest.skip("requires GPU with at least 2 GiB hot-buffer budget")

    # 64 x 300k float64 (n_mix=3): fits full-batch under Pallas for any >=2 GiB budget
    # (>=836k samples), while exceeding even the 4 GiB XLA cap (239,567 samples).
    rng = np.random.default_rng(31)
    n_comp, n_samples = 64, 300_000
    X = rng.standard_normal((n_comp, n_samples))

    m_auto = Amica(
        AmicaConfig(max_iter=2, do_newton=False, chunk_size="auto", estep="auto"),
        random_state=0,
    )
    m_auto.fit(X)
    assert m_auto.effective_chunk_size_ is None

    m_fused = Amica(
        AmicaConfig(max_iter=2, do_newton=False, chunk_size="auto", estep="fused"),
        random_state=0,
    )
    m_fused.fit(X)
    assert isinstance(m_fused.effective_chunk_size_, int)
    assert m_fused.effective_chunk_size_ < n_samples
