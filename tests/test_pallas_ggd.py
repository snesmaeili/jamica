"""Tests for the optional Pallas/Triton register-resident GGD E-step kernel."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from jamica import _pallas_ggd as pallas_mod
from jamica._ggd import fused_component_estep
from jamica._pallas_ggd import (
    HAS_PALLAS,
    can_use_pallas_estep,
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


def test_can_use_pallas_estep_disabled_on_non_gpu_backend(monkeypatch):
    """Pallas E-step dispatch stays off for CPU-placed arrays even if default_backend is gpu."""
    y = jnp.zeros((4, 512), dtype=jnp.float64)
    if not HAS_JAX or not pallas_mod.array_is_on_gpu(y):
        assert can_use_pallas_estep(y, n_mix=3) is False
        if HAS_JAX:
            monkeypatch.setattr(pallas_mod.jax, "default_backend", lambda: "gpu")
            assert pallas_mod.array_is_on_gpu(y) is False
            assert can_use_pallas_estep(y, n_mix=3) is False


@requires_pallas
def test_can_use_pallas_estep_eligibility_gates(monkeypatch):
    """GPU eligibility checks estep='auto', GPU device, 2D shape >= tile_b, and 1 <= n_mix <= 8."""
    monkeypatch.setattr(pallas_mod, "array_is_on_gpu", lambda _arr: True)

    y_ok = jnp.zeros((4, 256), dtype=jnp.float32)
    assert can_use_pallas_estep(y_ok, n_mix=1, estep="auto") is True
    assert can_use_pallas_estep(y_ok, n_mix=8, estep="auto") is True
    assert can_use_pallas_estep(y_ok, n_mix=3, estep="fused") is False
    assert can_use_pallas_estep(y_ok, n_mix=3, estep="classic") is False
    assert can_use_pallas_estep(y_ok, n_mix=0) is False
    assert can_use_pallas_estep(y_ok, n_mix=9) is False

    y_short = jnp.zeros((4, 255), dtype=jnp.float32)
    assert can_use_pallas_estep(y_short, n_mix=3) is False

    y_1d = jnp.zeros((512,), dtype=jnp.float32)
    assert can_use_pallas_estep(y_1d, n_mix=3) is False

    monkeypatch.setattr(pallas_mod, "HAS_PALLAS_TRITON", False)
    assert can_use_pallas_estep(y_ok, n_mix=3) is False
    monkeypatch.setattr(pallas_mod, "HAS_PALLAS_TRITON", True)

    monkeypatch.setattr(pallas_mod, "HAS_PALLAS", False)
    assert can_use_pallas_estep(y_ok, n_mix=3) is False


@requires_pallas
@pytest.mark.parametrize("dtype", ["float64", "mixed"])
@pytest.mark.parametrize("chunk_size", [None, 400])
def test_estep_auto_and_fused_bit_identical_on_cpu(dtype, chunk_size):
    """On CPU, estep='auto' and estep='fused' produce bit-identical fits."""
    from jamica import Amica, AmicaConfig

    try:
        cpu_devs = jax.devices("cpu")
    except RuntimeError:
        pytest.skip("requires a reachable JAX CPU device")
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
    with jax.default_device(cpu_devs[0]):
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
    y = jnp.dot(W_f32, data_f32)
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
        np.asarray(jnp.dot(g, y.T)), np.asarray(ref.gy_partial), rtol=1e-5, atol=1e-5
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


@requires_pallas
def test_canonical_ll_dtype_respects_disabled_x64():
    """Requesting float64 LL accumulation degrades cleanly to float32 when x64 is off."""
    prev = bool(pallas_mod.jax.config.x64_enabled)
    pallas_mod.jax.config.update("jax_enable_x64", False)
    try:
        assert pallas_mod._canonical_ll_dtype(jnp.float32, jnp.float64) == jnp.float32
        assert pallas_mod._canonical_ll_dtype(jnp.float32, None) == jnp.float32
    finally:
        pallas_mod.jax.config.update("jax_enable_x64", prev)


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
def test_gpu_estep_dispatch_policy(monkeypatch):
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
    try:
        cpu_devs = jax.devices("cpu")
    except RuntimeError:
        cpu_devs = []
    if cpu_devs:
        jax.clear_caches()
        calls["count"] = 0
        with jax.default_device(cpu_devs[0]):
            Amica(
                AmicaConfig(max_iter=3, do_newton=False, chunk_size=None, estep="auto"),
                random_state=0,
            ).fit(X)
        assert calls["count"] == 0

        jax.clear_caches()
        calls["count"] = 0
        X_cpu = jax.device_put(X, cpu_devs[0])
        Amica(
            AmicaConfig(max_iter=3, do_newton=False, chunk_size=None, estep="auto"),
            random_state=0,
        ).fit(X_cpu)
        assert calls["count"] == 0

    jax.clear_caches()
