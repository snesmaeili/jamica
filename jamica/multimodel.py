"""Multi-model AMICA core math (num_models > 1).

AMICA can model data as a mixture of M ICA models, each with its own unmixing
matrix W_h, center c_h, source-density parameters, and prior gamma_h. Each sample
is softly assigned to models via the model posterior

    P[h, t] = log p(x_t | model h) + log gamma_h          (per-model log-lik)
    v[h, t] = softmax_h(P[:, t])                           (model responsibility)

and every M-step sufficient statistic is weighted by v. The total log-likelihood
is a log-sum-exp over models. This is the mechanism for non-stationary data
(Palmer 2011; Hsu et al. 2018, NeuroImage).

Design: this module shares the single-pass vectorized GGD primitives in
:mod:`jamica._ggd` with the single-model accumulator, computing per-model GGD
terms, mixture responsibilities, and per-model log-likelihoods in one forward
sweep before weighting each model's statistics by its model posterior ``v_h``.
It also reuses the ``*_from_stats`` M-step helpers and
``apply_full_newton_correction`` (vmapped over the model axis). Every
accumulator is linear in ``u = v * z``, reproducing AMICA's joint
responsibility exactly.

**M=1 reduction (the parity guarantee):** with one model, ``v ≡ 1`` and
``Nv = n_total``; the v-weighted means become ordinary means, the per-model
normalizer ``Nv`` becomes ``n_total``, ``log gamma = log 1 = 0``, and the
log-sum-exp over a single model is the identity. Every quantity below then
matches the single-model fused step. The solver keeps the single-model path
entirely separate (this module is only used for num_models > 1), so this is a
second, defense-in-depth guarantee.

Shapes (leading model axis M; n = n_components, J = num_mix_comps):
    W_all, A_all          (M, n, n)
    c_all                 (M, n)
    alpha/mu/beta/rho_all (M, J, n)
    gm                    (M,)

GPU notes: on GPU, bit-identical results between runs require
``XLA_FLAGS="--xla_gpu_deterministic_ops=true"`` (29--35 s without vs
77--87 s with on the four multi-model scan tests). Automatic chunk sizing
(``chunk_size="auto"``) also keeps the XLA memory estimate for
``num_models > 1`` because post-fit :func:`compute_model_posteriors` and
sample-rejection :func:`compute_model_sample_loglik` run XLA.
"""

from __future__ import annotations

from functools import partial
from typing import Any, NamedTuple

from ._ggd import (
    accumulate_from_ggd_terms,
    ggd_forward_terms,
    ggd_log_coeff,
    ggd_source_loglik,
)
from ._schedule import (
    ScheduleConfig,
    ScheduleState,
    advance_schedule,
    compute_grad_norm,
    keep_old_unless,
    newton_active,
    select_schedule,
)
from .backend import HAS_JAX, array_is_on_gpu, jax, jnp
from .likelihood import compute_log_det_W
from .updates import (
    _rescale_columns,
    _update_A_W,
    apply_alpha_update_from_stats,
    apply_beta_update_from_stats,
    apply_full_newton_correction,
    apply_mu_update_from_stats,
    apply_rho_update_from_stats,
    compute_newton_terms_from_stats,
)


class MMChunkStats(NamedTuple):
    """Per-model sufficient statistics for one time-chunk (leading model axis M).

    Mirrors ``accumulators.ChunkStats`` field-for-field with an extra leading
    model axis, plus ``Nv`` (the v-mass per model). All accumulators are sums
    over time (and v-weighted); the M-step divides by ``Nv[h]`` per model.
    """

    gy_partial: jnp.ndarray  # (M, n, n)   = g_h @ y_h.T   (g is v-weighted)
    sigma2_partial: jnp.ndarray  # (M, n)      = sum_t v_h * y_h^2
    data_sum: jnp.ndarray  # (M, n)      = sum_t v_h * data_white  [for c]
    Nv: jnp.ndarray  # (M,)        = sum_t v_h               [for gamma]

    resp_sum: jnp.ndarray  # (M, J, n)   = sum(u)            [alpha/beta/rho denom]
    mu_numer: jnp.ndarray  # (M, J, n)   = sum(u*fp)
    mu_denom_le2: jnp.ndarray  # (M, J, n)
    beta_denom_le2: jnp.ndarray  # (M, J, n)
    rho_numer: jnp.ndarray  # (M, J, n)
    kappa_numer: jnp.ndarray  # (M, J, n)
    lambda_numer: jnp.ndarray  # (M, J, n)

    ll_sum: jnp.ndarray  # scalar      = sum_t logsumexp_h(P)   (multimodel LL)
    n_chunk: jnp.ndarray  # scalar      = n samples in chunk


def _model_softmax(
    model_ll: jnp.ndarray,
    gm: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute ``(P, LL_t, v)`` over models using a single shifted exponential."""
    P = model_ll + jnp.log(gm)[:, None]
    shift_m = jnp.max(P, axis=0, keepdims=True)
    shifted_m = jnp.exp(P - shift_m)
    denom_m = jnp.sum(shifted_m, axis=0, keepdims=True)
    LL_t = shift_m[0] + jnp.log(denom_m[0])
    v = shifted_m / denom_m
    return P, LL_t, v


def _model_posteriors_from_data(
    data_white, W_all, c_all, alpha_all, mu_all, beta_all, rho_all, gm, log_det_sphere
):
    """E-step model log-lik P and posteriors v for a (chunk of) data.

    Returns ``(P, LL_t, v, y_all)``:
        P     (M, T)  per-model log p(x|h) + log gamma_h
        LL_t  (T,)    logsumexp_h(P)  (the multimodel per-sample LL)
        v     (M, T)  softmax_h(P)    (model posteriors)
        y_all (M, n, T) per-model sources
    """
    y_all = jax.vmap(lambda W, c: jnp.dot(W, data_white - c[:, None]))(W_all, c_all)
    log_det_W_all = jax.vmap(compute_log_det_W)(W_all)  # (M,)
    src_ll_all = jax.vmap(ggd_source_loglik)(y_all, alpha_all, mu_all, beta_all, rho_all)
    model_ll = src_ll_all + log_det_W_all[:, None] + log_det_sphere
    P, LL_t, v = _model_softmax(model_ll, gm)
    return P, LL_t, v, y_all


@partial(
    jax.jit,
    static_argnames=("rho_mode", "compute_rho", "compute_newton", "acc_dtype", "estep"),
)
def _compute_chunk_stats_mm_jit(
    data_white_chunk: jnp.ndarray,
    W_all: jnp.ndarray,
    c_all: jnp.ndarray,
    alpha_all: jnp.ndarray,
    mu_all: jnp.ndarray,
    beta_all: jnp.ndarray,
    rho_all: jnp.ndarray,
    gm: jnp.ndarray,
    log_det_sphere: float,
    sample_weight: jnp.ndarray | None = None,
    *,
    rho_mode: str = "general",
    compute_rho: bool = True,
    compute_newton: bool = True,
    log_det_W_all: jnp.ndarray | None = None,
    log_coeff_all: jnp.ndarray | None = None,
    acc_dtype=None,
    estep: str = "auto",
) -> MMChunkStats:
    """JIT-compiled implementation of :func:`compute_chunk_stats_mm`."""
    n_chunk = data_white_chunk.shape[1]
    dtype = W_all.dtype
    # Force IEEE float32 (not 10-bit TF32) on GPU matmuls in mixed mode
    # (float32 E-step, float64 accumulation) so per-model E-step projections
    # and g @ y.T preserve full 24-bit mantissa precision.
    dot_kwargs = (
        {"precision": jax.lax.Precision.HIGHEST}
        if (HAS_JAX and acc_dtype is not None and jnp.dtype(acc_dtype) != dtype)
        else {}
    )

    y_all = jax.vmap(lambda W, c: jnp.dot(W, data_white_chunk - c[:, None], **dot_kwargs))(
        W_all, c_all
    )
    ldW_all = jax.vmap(compute_log_det_W)(W_all) if log_det_W_all is None else log_det_W_all

    use_pallas = False
    if estep == "auto" and array_is_on_gpu(y_all):
        # Import _pallas_ggd lazily on the GPU auto-estep path only so CPU and
        # NumPy fits never import jax.experimental.pallas.
        _can_use_pallas_mm: Any = globals().get("can_use_pallas_estep_mm")
        if _can_use_pallas_mm is None:
            from ._pallas_ggd import can_use_pallas_estep_mm

            _can_use_pallas_mm = can_use_pallas_estep_mm
        use_pallas = _can_use_pallas_mm(y_all, alpha_all.shape[1], estep=estep)
    if use_pallas:
        lc_all = (
            jax.vmap(partial(ggd_log_coeff, dtype=dtype))(alpha_all, beta_all, rho_all)
            if log_coeff_all is None
            else log_coeff_all
        )
        _pallas_mm_sll: Any = globals().get("pallas_mm_source_loglik")
        if _pallas_mm_sll is None:
            from ._pallas_ggd import pallas_mm_source_loglik

            _pallas_mm_sll = pallas_mm_source_loglik
        src_ll_all = _pallas_mm_sll(
            y_all,
            alpha_all,
            mu_all,
            beta_all,
            rho_all,
            rho_mode=rho_mode,
            log_coeff_all=lc_all,
        )
        model_ll = src_ll_all + ldW_all[:, None] + log_det_sphere
    else:
        if log_coeff_all is None:
            fwd_fn = partial(ggd_forward_terms, rho_mode=rho_mode, need_log_abs=compute_rho)
            y_sc_all, log_abs_all, tmpy_all, resp_all, src_ll_comp_all = jax.vmap(fwd_fn)(
                y_all, alpha_all, mu_all, beta_all, rho_all
            )
        else:

            def _fwd_with_coeff(y_h, a_h, m_h, b_h, r_h, lc_h):
                return ggd_forward_terms(
                    y_h,
                    a_h,
                    m_h,
                    b_h,
                    r_h,
                    rho_mode=rho_mode,
                    need_log_abs=compute_rho,
                    log_coeff=lc_h,
                )

            y_sc_all, log_abs_all, tmpy_all, resp_all, src_ll_comp_all = jax.vmap(_fwd_with_coeff)(
                y_all, alpha_all, mu_all, beta_all, rho_all, log_coeff_all
            )
        model_ll = jnp.sum(src_ll_comp_all, axis=1) + ldW_all[:, None] + log_det_sphere

    _P, LL_t, v = _model_softmax(model_ll, gm)

    # Likelihood sample rejection (single global mask across models): fold the 0/1
    # sample_weight into the model posteriors so rejected samples drop out of every
    # per-model M-step sum AND the effective counts (Nv / n_chunk / ll_sum). None on
    # the no-rejection path -> taken at trace time, so that graph is byte-identical.
    if sample_weight is None:
        vw = v
        ll_sum = jnp.sum(LL_t if acc_dtype is None else LL_t.astype(acc_dtype))
        n_eff = jnp.asarray(n_chunk, dtype=dtype if acc_dtype is None else acc_dtype)
    else:
        vw = v * sample_weight[None, :]
        ll_w = LL_t * sample_weight
        ll_sum = jnp.sum(ll_w if acc_dtype is None else ll_w.astype(acc_dtype))
        n_eff = (
            jnp.sum(sample_weight).astype(dtype)
            if acc_dtype is None
            else jnp.sum(sample_weight.astype(acc_dtype))
        )
    Nv = jnp.sum(vw, axis=1)  # (M,) — effective per-model good count

    # v-weighted center numerator and second moment (per model)
    data_sum = (
        jnp.dot(vw, data_white_chunk.T)
        if acc_dtype is None
        else jnp.dot(vw.astype(acc_dtype), data_white_chunk.astype(acc_dtype).T)
    )  # (M, n)
    sigma2_partial = (
        jnp.einsum("mct,mt->mc", y_all * y_all, vw, **dot_kwargs)
        if compute_newton
        else jnp.zeros((W_all.shape[0], W_all.shape[1]), dtype=dtype)
    )

    if use_pallas:
        _pallas_mm_est: Any = globals().get("pallas_mm_weighted_estep")
        if _pallas_mm_est is None:
            from ._pallas_ggd import pallas_mm_weighted_estep

            _pallas_mm_est = pallas_mm_weighted_estep
        (
            (
                resp_sum,
                mu_numer,
                mu_denom_le2,
                beta_denom_le2,
                rho_numer,
                kappa_numer,
                lambda_numer,
            ),
            g_all,
        ) = _pallas_mm_est(
            y_all,
            alpha_all,
            mu_all,
            beta_all,
            rho_all,
            vw,
            rho_mode=rho_mode,
            compute_rho=compute_rho,
            compute_newton=compute_newton,
            log_coeff_all=lc_all,
        )
        gy = jax.vmap(lambda g_h, y_h: jnp.dot(g_h, y_h.T, **dot_kwargs))(g_all, y_all)
    else:

        def _accum_model(y_h, y_sc, log_abs_h, tmpy_h, resp_h, vw_h, beta_h, rho_h):
            stats7, g = accumulate_from_ggd_terms(
                y_sc,
                log_abs_h,
                tmpy_h,
                resp_h,
                beta_h,
                rho_h,
                vw_h,
                rho_mode=rho_mode,
                compute_rho=compute_rho,
                compute_newton=compute_newton,
            )
            gy = jnp.dot(g, y_h.T, **dot_kwargs)
            return (gy, *stats7)

        (
            gy,
            resp_sum,
            mu_numer,
            mu_denom_le2,
            beta_denom_le2,
            rho_numer,
            kappa_numer,
            lambda_numer,
        ) = jax.vmap(_accum_model)(
            y_all, y_sc_all, log_abs_all, tmpy_all, resp_all, vw, beta_all, rho_all
        )

    return MMChunkStats(
        gy_partial=gy,
        sigma2_partial=sigma2_partial,
        data_sum=data_sum,
        Nv=Nv,
        resp_sum=resp_sum,
        mu_numer=mu_numer,
        mu_denom_le2=mu_denom_le2,
        beta_denom_le2=beta_denom_le2,
        rho_numer=rho_numer,
        kappa_numer=kappa_numer,
        lambda_numer=lambda_numer,
        ll_sum=ll_sum,
        n_chunk=n_eff,
    )


def compute_chunk_stats_mm(
    data_white_chunk: jnp.ndarray,
    W_all: jnp.ndarray,
    c_all: jnp.ndarray,
    alpha_all: jnp.ndarray,
    mu_all: jnp.ndarray,
    beta_all: jnp.ndarray,
    rho_all: jnp.ndarray,
    gm: jnp.ndarray,
    log_det_sphere: float,
    sample_weight: jnp.ndarray | None = None,
    *,
    rho_mode: str = "general",
    compute_rho: bool = True,
    compute_newton: bool = True,
    log_det_W_all: jnp.ndarray | None = None,
    log_coeff_all: jnp.ndarray | None = None,
    acc_dtype=None,
    estep: str = "auto",
) -> MMChunkStats:
    """Multimodel E-step sufficient statistics for one time-chunk.

    On GPU with ``estep="auto"`` and an eligible shape, dispatches to the
    two-pass register-resident Pallas/Triton kernels (Pass 1 computes per-model
    source log-likelihoods and posteriors ``v`` without materializing
    ``(M, n_comp, n_mix, n_chunk)`` or ``(M, n_comp, n_chunk)`` intermediates;
    Pass 2 accumulates all seven v-weighted sufficient statistics and score
    ``g`` in registers). Otherwise evaluates the vectorized XLA generalized-
    Gaussian forward pass once per model and derives every v-weighted M-step
    accumulator from the cached forward terms. ``data_white_chunk`` is the
    uncentered whitened data (each model subtracts its own ``c_h``).
    """
    ref_arr = (
        data_white_chunk
        if (
            HAS_JAX
            and isinstance(data_white_chunk, jax.Array)
            and not isinstance(data_white_chunk, jax.core.Tracer)
        )
        else W_all
    )
    eff_estep = "fused" if (estep == "auto" and not array_is_on_gpu(ref_arr)) else estep
    return _compute_chunk_stats_mm_jit(
        data_white_chunk,
        W_all,
        c_all,
        alpha_all,
        mu_all,
        beta_all,
        rho_all,
        gm,
        log_det_sphere,
        sample_weight,
        rho_mode=rho_mode,
        compute_rho=compute_rho,
        compute_newton=compute_newton,
        log_det_W_all=log_det_W_all,
        log_coeff_all=log_coeff_all,
        acc_dtype=acc_dtype,
        estep=eff_estep,
    )


def zero_stats_mm(n_models: int, n_comp: int, n_mix: int, dtype=jnp.float64) -> MMChunkStats:
    """Zero-initialized multimodel accumulator (for the chunked outer loop)."""
    z_mnn = jnp.zeros((n_models, n_comp, n_comp), dtype=dtype)
    z_mn = jnp.zeros((n_models, n_comp), dtype=dtype)
    z_m = jnp.zeros((n_models,), dtype=dtype)
    z_mjn = jnp.zeros((n_models, n_mix, n_comp), dtype=dtype)
    z_s = jnp.asarray(0.0, dtype=dtype)
    return MMChunkStats(
        gy_partial=z_mnn,
        sigma2_partial=z_mn,
        data_sum=z_mn,
        Nv=z_m,
        resp_sum=z_mjn,
        mu_numer=z_mjn,
        mu_denom_le2=z_mjn,
        beta_denom_le2=z_mjn,
        rho_numer=z_mjn,
        kappa_numer=z_mjn,
        lambda_numer=z_mjn,
        ll_sum=z_s,
        n_chunk=z_s,
    )


def add_stats_mm(a: MMChunkStats, b: MMChunkStats) -> MMChunkStats:
    """Element-wise sum of two MMChunkStats (accumulate across chunks)."""
    return MMChunkStats(*(getattr(a, f) + getattr(b, f) for f in MMChunkStats._fields))


def _cast_stats_mm(stats: MMChunkStats, dtype) -> MMChunkStats:
    """Cast every field of ``MMChunkStats`` to ``dtype``."""
    return MMChunkStats(
        *(jnp.asarray(getattr(stats, f), dtype=dtype) for f in MMChunkStats._fields)
    )


def accumulate_stats_mm(
    data_white: jnp.ndarray,
    W_all: jnp.ndarray,
    c_all: jnp.ndarray,
    alpha_all: jnp.ndarray,
    mu_all: jnp.ndarray,
    beta_all: jnp.ndarray,
    rho_all: jnp.ndarray,
    gm: jnp.ndarray,
    log_det_sphere: float,
    sample_weight: jnp.ndarray | None = None,
    block_size: int | None = None,
    *,
    rho_mode: str = "general",
    compute_rho: bool = True,
    compute_newton: bool = True,
    estep_dtype=None,
    estep: str = "auto",
) -> MMChunkStats:
    """Accumulate multi-model E-step statistics, optionally blocking the time axis.

    Mirrors :func:`jamica.accumulators.accumulate_stats`: when ``block_size`` is
    smaller than ``n_samples``, loops over fixed-size blocks with
    ``jax.lax.fori_loop`` so the whole E-step stays inside one compiled XLA
    program instead of paying per-chunk Python dispatch overhead. When
    ``estep_dtype`` differs from ``W_all.dtype`` (mixed precision), each chunk
    is evaluated in ``estep_dtype`` and cast up to ``W_all.dtype`` before
    accumulating across blocks, with ``log_det_sphere`` folded in once in
    ``W_all.dtype``.
    """
    n_samples = data_white.shape[1]
    n_comp = W_all.shape[1]
    acc_dtype = W_all.dtype
    e_dtype = acc_dtype if estep_dtype is None else jnp.dtype(estep_dtype)
    mixed = e_dtype != acc_dtype
    ref_arr = (
        data_white
        if (
            HAS_JAX
            and isinstance(data_white, jax.Array)
            and not isinstance(data_white, jax.core.Tracer)
        )
        else W_all
    )
    eff_estep = "fused" if (estep == "auto" and not array_is_on_gpu(ref_arr)) else estep

    if not mixed and (block_size is None or block_size >= n_samples):
        return compute_chunk_stats_mm(
            data_white,
            W_all,
            c_all,
            alpha_all,
            mu_all,
            beta_all,
            rho_all,
            gm,
            log_det_sphere,
            sample_weight,
            rho_mode=rho_mode,
            compute_rho=compute_rho,
            compute_newton=compute_newton,
            estep=eff_estep,
        )

    # Hoist block-invariant per-model log |det(W)| and GGD normalizing weights.
    log_det_W_all = jax.vmap(compute_log_det_W)(W_all)
    if mixed:
        data_e = data_white if data_white.dtype == e_dtype else data_white.astype(e_dtype)
        sw_e = (
            None
            if sample_weight is None
            else (
                sample_weight if sample_weight.dtype == e_dtype else sample_weight.astype(e_dtype)
            )
        )
        W_e = W_all.astype(e_dtype)
        c_e = c_all.astype(e_dtype)
        a_e = alpha_all.astype(e_dtype)
        m_e = mu_all.astype(e_dtype)
        b_e = beta_all.astype(e_dtype)
        r_e = rho_all.astype(e_dtype)
        gm_e = gm.astype(e_dtype)
        ldW_e = log_det_W_all.astype(e_dtype)
        log_coeff_e = jax.vmap(partial(ggd_log_coeff, dtype=e_dtype))(a_e, b_e, r_e)
    else:
        data_e, sw_e = data_white, sample_weight
        W_e, c_e, a_e, m_e, b_e, r_e, gm_e = (
            W_all,
            c_all,
            alpha_all,
            mu_all,
            beta_all,
            rho_all,
            gm,
        )
        ldW_e = log_det_W_all
        log_coeff_e = jax.vmap(partial(ggd_log_coeff, dtype=acc_dtype))(
            alpha_all, beta_all, rho_all
        )

    if block_size is None or block_size >= n_samples:
        totals = _cast_stats_mm(
            compute_chunk_stats_mm(
                data_e,
                W_e,
                c_e,
                a_e,
                m_e,
                b_e,
                r_e,
                gm_e,
                0.0,
                sw_e,
                rho_mode=rho_mode,
                compute_rho=compute_rho,
                compute_newton=compute_newton,
                log_det_W_all=ldW_e,
                log_coeff_all=log_coeff_e,
                acc_dtype=acc_dtype,
                estep=eff_estep,
            ),
            acc_dtype,
        )
        return totals._replace(ll_sum=totals.ll_sum + totals.n_chunk * log_det_sphere)

    def _cols(arr, start, size):
        if HAS_JAX:
            return jax.lax.dynamic_slice(arr, (0, start), (n_comp, size))
        return arr[:, start : start + size]

    def _elems(arr, start, size):
        if HAS_JAX:
            return jax.lax.dynamic_slice(arr, (start,), (size,))
        return arr[start : start + size]

    def block_stats(start, size):
        chunk = _cols(data_e, start, size)
        w = None if sw_e is None else _elems(sw_e, start, size)
        stats = compute_chunk_stats_mm(
            chunk,
            W_e,
            c_e,
            a_e,
            m_e,
            b_e,
            r_e,
            gm_e,
            0.0 if mixed else log_det_sphere,
            w,
            rho_mode=rho_mode,
            compute_rho=compute_rho,
            compute_newton=compute_newton,
            log_det_W_all=ldW_e,
            log_coeff_all=log_coeff_e,
            acc_dtype=acc_dtype if mixed else None,
            estep=eff_estep,
        )
        return _cast_stats_mm(stats, acc_dtype) if mixed else stats

    n_full = n_samples // block_size
    tail = n_samples - n_full * block_size

    totals = block_stats(0, block_size)
    if HAS_JAX:
        totals = jax.lax.fori_loop(
            1,
            n_full,
            lambda k, acc: add_stats_mm(acc, block_stats(k * block_size, block_size)),
            totals,
        )
    else:
        for k in range(1, n_full):
            totals = add_stats_mm(totals, block_stats(k * block_size, block_size))
    if tail:
        totals = add_stats_mm(totals, block_stats(n_full * block_size, tail))
    if mixed:
        totals = totals._replace(ll_sum=totals.ll_sum + totals.n_chunk * log_det_sphere)
    return totals


@partial(
    jax.jit,
    static_argnames=[
        "do_newton",
        "update_c",
        "doscaling",
        "update_alpha",
        "update_mu",
        "update_beta",
        "update_rho",
        "sched_cfg",
    ],
)
def m_step_mm(
    totals: MMChunkStats,
    W_all,
    A_all,
    c_all,
    alpha_all,
    mu_all,
    beta_all,
    rho_all,
    gm,
    n_total,
    iteration,
    newt_start_iter,
    invsigmin,
    invsigmax,
    minrho,
    maxrho,
    do_newton: bool,
    update_c: bool,
    doscaling: bool,
    update_alpha: bool = True,
    update_mu: bool = True,
    update_beta: bool = True,
    update_rho: bool = True,
    *,
    sched_state: ScheduleState,
    sched_cfg: ScheduleConfig,
):
    """Multimodel M-step: per-model parameter update (vmapped) + gamma update.

    Per-model normalizer is ``Nv[h]`` (= n_total at M=1). Reuses the single-model
    ``*_from_stats`` helpers, ``apply_full_newton_correction``, and the shared
    :mod:`jamica._schedule` state machine. Guards all state outputs on
    ``is_good & ~should_stop`` so a NaN/Inf or converged exit never overwrites
    the previous valid parameters.
    """
    n_comp = W_all.shape[1]
    dtype = W_all.dtype
    eye = jnp.eye(n_comp, dtype=dtype)
    use_newton_now = newton_active(do_newton, iteration, newt_start_iter)

    # Pass 1: compute per-model update directions dAk_h and Hessian PD flags
    # before selecting the step learning rate (fall back to natural-gradient
    # ceiling if any model's Hessian fails positive definiteness).
    def _direction_per_model(gy_h, sig_h, Nv_h, rs_h, kn_h, ln_h, A_h, mu_h, beta_h):
        safe_Nv = jnp.maximum(Nv_h, 1e-30)
        gy = (gy_h / safe_Nv).astype(dtype)
        dA_local = eye - gy

        def _apply_newton(_):
            sigma2, kappa, lambda_ = compute_newton_terms_from_stats(
                sig_h, rs_h, kn_h, ln_h, mu_h, beta_h, safe_Nv
            )
            lambda_pos = jnp.all(lambda_ > 0)
            Wtmp_n, posdef_n = apply_full_newton_correction(dA_local, sigma2, kappa, lambda_)
            is_valid = lambda_pos & posdef_n
            return jnp.where(is_valid, Wtmp_n, dA_local).astype(dtype), is_valid

        def _skip(_):
            return dA_local, jnp.array(False)

        if do_newton:
            Wtmp, newton_used_h = jax.lax.cond(use_newton_now, _apply_newton, _skip, None)
        else:
            Wtmp = dA_local
            newton_used_h = jnp.array(False)

        return A_h @ Wtmp, newton_used_h

    dAk_all, newton_all = jax.vmap(_direction_per_model)(
        totals.gy_partial,
        totals.sigma2_partial,
        totals.Nv,
        totals.resp_sum,
        totals.kappa_numer,
        totals.lambda_numer,
        A_all,
        mu_all,
        beta_all,
    )

    ll = totals.ll_sum / n_total / n_comp
    all_newton = jnp.all(newton_all)
    grad_norm = compute_grad_norm(dAk_all)
    sched_cand, lrate_eff, rholrate_eff, should_stop = advance_schedule(
        sched_state, sched_cfg, ll, grad_norm, all_newton, iteration
    )

    # Pass 2: batched LU inversion outside vmap (avoids vmap(lax.cond) running
    # both inv and pinv), then apply per-model density and center updates.
    A_upd_all, W_upd_all, is_good_all = _update_A_W(A_all, W_all, dAk_all, lrate_eff)

    def _update_per_model(
        ds_h,
        Nv_h,
        rs_h,
        mn_h,
        mdle_h,
        bdle_h,
        rn_h,
        W_h,
        A_h,
        c_h,
        alpha_h,
        mu_h,
        beta_h,
        rho_h,
    ):
        safe_Nv = jnp.maximum(Nv_h, 1e-30)
        A_new, W_new = A_h, W_h

        alpha_new = apply_alpha_update_from_stats(rs_h, safe_Nv) if update_alpha else alpha_h
        mu_new = apply_mu_update_from_stats(mu_h, mn_h, mdle_h) if update_mu else mu_h
        beta_new = (
            apply_beta_update_from_stats(beta_h, rs_h, bdle_h, invsigmin, invsigmax)
            if update_beta
            else beta_h
        )
        rho_new = (
            apply_rho_update_from_stats(rho_h, rn_h, rs_h, rholrate_eff, minrho, maxrho)
            if update_rho
            else rho_h
        )
        c_new = ds_h / safe_Nv if update_c else c_h

        if doscaling:
            A_new, W_new, mu_new, beta_new = _rescale_columns(A_new, W_new, mu_new, beta_new)

        return W_new, A_new, c_new, alpha_new, mu_new, beta_new, rho_new

    (W_new, A_new, c_new, alpha_new, mu_new, beta_new, rho_new) = jax.vmap(_update_per_model)(
        totals.data_sum,
        totals.Nv,
        totals.resp_sum,
        totals.mu_numer,
        totals.mu_denom_le2,
        totals.beta_denom_le2,
        totals.rho_numer,
        W_upd_all,
        A_upd_all,
        c_all,
        alpha_all,
        mu_all,
        beta_all,
        rho_all,
    )

    # gamma update: gm_h = Nv_h / n_total (already sums to 1 since sum_h Nv = n_total)
    gm_new = jnp.maximum(totals.Nv / n_total, 1e-30)
    gm_new = gm_new / jnp.sum(gm_new)

    is_good = jnp.isfinite(ll) & jnp.all(is_good_all) & jnp.all(jnp.isfinite(gm_new))
    do_apply = is_good & (~should_stop)

    W_new, A_new, c_new, alpha_new, mu_new, beta_new, rho_new, gm_new = keep_old_unless(
        do_apply,
        (W_new, A_new, c_new, alpha_new, mu_new, beta_new, rho_new, gm_new),
        (W_all, A_all, c_all, alpha_all, mu_all, beta_all, rho_all, gm),
    )
    new_sched_state = select_schedule(is_good, sched_cand, sched_state)

    return (
        W_new,
        A_new,
        c_new,
        alpha_new,
        mu_new,
        beta_new,
        rho_new,
        gm_new,
        ll,
        is_good,
        all_newton,
        new_sched_state,
        should_stop,
    )


def _blocked_posteriors(data_white, args, log_det_sphere, chunk_size, pick):
    """Run ``_model_posteriors_from_data`` over time blocks and concatenate ``pick``.

    The returned quantities are per-sample, but the intermediate per-model sources
    are (M, n_components, n_samples); blocking bounds that to the chunk length.
    Each sample depends only on itself, so blocked and full-batch results agree.
    """
    n_samples = data_white.shape[1]
    if chunk_size is None or chunk_size >= n_samples:
        return pick(_model_posteriors_from_data(data_white, *args, log_det_sphere))
    blocks = [
        pick(_model_posteriors_from_data(data_white[:, s : s + chunk_size], *args, log_det_sphere))
        for s in range(0, n_samples, chunk_size)
    ]
    return jnp.concatenate(blocks, axis=-1)


def compute_model_sample_loglik(
    data_white,
    W_all,
    c_all,
    alpha_all,
    mu_all,
    beta_all,
    rho_all,
    gm,
    log_det_sphere: float = 0.0,
    chunk_size: int | None = None,
) -> jnp.ndarray:
    """Per-sample mixture log-likelihood LL_t (n_samples,) for fitted parameters.

    Used by likelihood-based sample rejection, which evaluates it once per
    rejection round inside the EM loop. See ``chunk_size`` on
    :func:`compute_model_posteriors`.
    """
    args = (W_all, c_all, alpha_all, mu_all, beta_all, rho_all, gm)
    return _blocked_posteriors(data_white, args, log_det_sphere, chunk_size, lambda r: r[1])


def compute_model_posteriors(
    data_white,
    W_all,
    c_all,
    alpha_all,
    mu_all,
    beta_all,
    rho_all,
    gm,
    log_det_sphere: float = 0.0,
    chunk_size: int | None = None,
) -> jnp.ndarray:
    """Model posterior time-course v (M, n_samples) for fitted parameters.

    Called once after fitting to populate ``AmicaResult.model_posteriors_`` —
    the p(h|t) curve that tracks which regime is active (Hsu 2018).

    Parameters
    ----------
    chunk_size : int | None
        Process the time axis in blocks of this many samples. ``None`` computes
        in one pass. The returned posteriors are (M, n_samples) either way, but
        the intermediate per-model sources are (M, n_components, n_samples), so
        a full-batch pass on a long recording can dominate peak memory even when
        the fit itself was chunked. Chunking bounds that intermediate to
        (M, n_components, chunk_size); results are identical because each sample's
        posterior depends only on that sample.
    """
    args = (W_all, c_all, alpha_all, mu_all, beta_all, rho_all, gm)
    return _blocked_posteriors(data_white, args, log_det_sphere, chunk_size, lambda r: r[2])


def __getattr__(name: str):
    """Lazily resolve GPU-only Pallas helpers on explicit attribute access."""
    if name in (
        "can_use_pallas_estep_mm",
        "pallas_mm_source_loglik",
        "pallas_mm_weighted_estep",
    ):
        from . import _pallas_ggd

        return getattr(_pallas_ggd, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
