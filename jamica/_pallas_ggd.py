"""Register-resident Pallas/Triton GPU kernel for the generalized-Gaussian E-step.

This private module provides an optional GPU-only fused kernel that evaluates
the generalized-Gaussian mixture forward pass, mixture responsibilities, score
function ``g``, per-component log-likelihoods, and all seven M-step sufficient
statistics inside on-chip registers over tiles of ``tile_b`` samples. By
unrolling statically across the mixture axis ``n_mix`` inside each
``(component, tile)`` program, no ``(n_comp, n_mix, n_samples)`` intermediate
tensors are materialized in device memory.

Availability is feature-detected lazily from :mod:`jax.experimental.pallas` so
installations running the NumPy fallback or JAX versions without Pallas import
this module with zero extra dependencies. The kernels are only dispatched on
GPU backends via :func:`can_use_pallas_estep` (single-model) and
:func:`can_use_pallas_estep_mm` (multi-model); CPU and NumPy fits continue to
use the vectorized XLA path unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._ggd import _validate_rho_mode, fused_component_estep, ggd_log_coeff, ggd_source_loglik
from .backend import HAS_JAX, jax, jnp

pl: Any = None
pltriton: Any = None
HAS_PALLAS = False
HAS_PALLAS_TRITON = False

if HAS_JAX:
    try:
        import jax.experimental.pallas as _pl

        pl = _pl
        HAS_PALLAS = True
    except Exception:  # pragma: no cover
        pl = None
        HAS_PALLAS = False

    if HAS_PALLAS:
        try:
            import jaxlib.triton as _jaxlib_triton  # noqa: F401
            from jax.experimental.pallas import triton as _pltriton

            _pltriton.CompilerParams()
            pltriton = _pltriton
            HAS_PALLAS_TRITON = True
        except Exception:  # pragma: no cover
            pltriton = None
            HAS_PALLAS_TRITON = False

_PALLAS_MAX_MIX = 8
_PALLAS_TILE_B = 256
_GPU_PLATFORMS = ("gpu", "cuda", "rocm")


def array_is_on_gpu(arr: Any) -> bool:
    """Return whether ``arr`` resides on a GPU device.

    Checks the concrete array's device placement first so CPU-placed fits on a
    GPU host never dispatch to the GPU kernel. When ``arr`` is a JAX tracer
    inside an outer JIT context, checks ``jax.config.jax_default_device`` if
    set, falling back to ``jax.default_backend()`` only when no explicit device
    context is present.
    """
    if not HAS_JAX:
        return False
    if isinstance(arr, jax.Array) and not isinstance(arr, jax.core.Tracer):
        try:
            devices = arr.devices()
            return bool(devices) and all(
                getattr(d, "platform", "") in _GPU_PLATFORMS for d in devices
            )
        except Exception:
            return False
    default_dev = getattr(jax.config, "jax_default_device", None)
    if default_dev is not None:
        return getattr(default_dev, "platform", "") in _GPU_PLATFORMS
    try:
        return jax.default_backend() in _GPU_PLATFORMS
    except Exception:
        return False


def pallas_estep_eligible_for_shape(
    n_samples: int,
    n_mix: int,
    *,
    estep: str = "auto",
    num_models: int = 1,
    tile_b: int = _PALLAS_TILE_B,
) -> bool:
    """Return whether runtime, config, and shape support single-model Pallas auto-chunking.

    Checks everything required by :func:`can_use_pallas_estep` except device
    placement so auto-chunking and runtime dispatch share a single source of
    truth for eligibility boundaries.

    Intentionally returns ``False`` for ``num_models > 1``: although the
    multi-model EM loop dispatches to the register-resident Pallas GPU kernels
    via :func:`can_use_pallas_estep_mm`, post-fit
    :func:`~jamica.multimodel.compute_model_posteriors` and sample-rejection
    :func:`~jamica.multimodel.compute_model_sample_loglik` still run XLA
    (~0.56x XLA = 14.6-21.7 GiB full-batch on 64 x 785,328 float64, ~4.6x
    above the Pallas EM peak), so multi-model auto-chunking keeps the XLA
    memory estimate.
    """
    if estep != "auto" or num_models != 1:
        return False
    if not (HAS_JAX and HAS_PALLAS and HAS_PALLAS_TRITON):
        return False
    if n_mix < 1 or n_mix > _PALLAS_MAX_MIX:
        return False
    return n_samples >= tile_b


def _can_use_pallas_common(
    y: Any,
    n_mix: int,
    *,
    estep: str,
    tile_b: int,
    expected_ndim: int,
) -> bool:
    """Shared eligibility check for 2D single-model and 3D multi-model kernels."""
    if getattr(y, "ndim", 0) != expected_ndim:
        return False
    if any(dim < 1 for dim in y.shape[:-1]):
        return False
    if not pallas_estep_eligible_for_shape(
        y.shape[-1], n_mix, estep=estep, num_models=1, tile_b=tile_b
    ):
        return False
    return array_is_on_gpu(y)


def can_use_pallas_estep(
    y: Any,
    n_mix: int,
    *,
    estep: str = "auto",
    tile_b: int = _PALLAS_TILE_B,
) -> bool:
    """Return whether the single-model register-resident Pallas GPU kernel is eligible.

    Requires ``estep == "auto"``, JAX with Pallas/Triton support, ``y`` placed
    on a GPU device, a 2D source activation tensor with at least ``tile_b``
    samples, and ``1 <= n_mix <= 8`` so the statically unrolled mixture loop
    stays register-resident.
    """
    return _can_use_pallas_common(y, n_mix, estep=estep, tile_b=tile_b, expected_ndim=2)


def can_use_pallas_estep_mm(
    y_all: Any,
    n_mix: int,
    *,
    estep: str = "auto",
    tile_b: int = _PALLAS_TILE_B,
) -> bool:
    """Return whether the multi-model register-resident Pallas GPU kernel is eligible.

    Requires ``estep == "auto"``, JAX with Pallas/Triton support, ``y_all``
    placed on a GPU device, a 3D source activation tensor
    ``(n_models, n_comp, n_samples)`` with at least ``tile_b`` samples, and
    ``1 <= n_mix <= 8``.
    """
    return _can_use_pallas_common(y_all, n_mix, estep=estep, tile_b=tile_b, expected_ndim=3)


def _canonical_ll_dtype(y_dtype: Any, ll_acc_dtype: Any) -> Any:
    """Resolve the effective scalar log-likelihood accumulation dtype."""
    if ll_acc_dtype is None:
        return y_dtype
    if HAS_JAX and not jax.config.x64_enabled and np.dtype(ll_acc_dtype) == np.float64:
        return jnp.float32
    return jnp.dtype(ll_acc_dtype)


def _reduce_source_ll(
    source_ll_per_comp: jnp.ndarray,
    sample_weight: jnp.ndarray | None,
    ll_dtype: Any,
) -> jnp.ndarray:
    """Reduce ``(n_comp, n_samples)`` source log-likelihoods to a scalar sum."""
    source_ll = jnp.sum(source_ll_per_comp, axis=0)
    if sample_weight is not None:
        source_ll = sample_weight * source_ll
    if source_ll.dtype != ll_dtype:
        source_ll = source_ll.astype(ll_dtype)
    return jnp.sum(source_ll)


def pallas_fused_component_estep(
    y: jnp.ndarray,
    alpha: jnp.ndarray,
    mu: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    sample_weight: jnp.ndarray | None = None,
    *,
    rho_mode: str = "general",
    compute_rho: bool = True,
    compute_newton: bool = True,
    log_coeff: jnp.ndarray | None = None,
    tile_b: int = _PALLAS_TILE_B,
    return_ll_sum: bool = False,
    ll_acc_dtype: Any = None,
    compute_ll: bool = True,
    interpret: bool = False,
) -> tuple[tuple[jnp.ndarray, ...], jnp.ndarray, jnp.ndarray]:
    """Register-resident Pallas/Triton fused GGD E-step.

    Computes the same sufficient statistics ``stats7``, score ``g``, and source
    log-likelihood as :func:`jamica._ggd.fused_component_estep`, tiling the
    sample axis in blocks of ``tile_b`` (a positive power of two) with every
    ``BlockSpec`` shape a power of two for Triton lowering. Any trailing
    remainder shorter than ``tile_b`` is evaluated with
    :func:`~jamica._ggd.fused_component_estep` and combined with the tiled
    result.

    Parameters
    ----------
    y : jnp.ndarray, shape (n_comp, n_samples)
        Source activations.
    alpha, mu, beta, rho : jnp.ndarray, shape (n_mix, n_comp)
        Generalized-Gaussian mixture parameters.
    sample_weight : jnp.ndarray or None, shape (n_samples,)
        Optional per-sample weight mask.
    rho_mode : {"general", "laplace", "gaussian"}, default="general"
        Static specialization for fixed ``rho``.
    compute_rho : bool, default=True
        Whether to accumulate ``rho_numer``. When ``False``, returns zeros.
    compute_newton : bool, default=True
        Whether to accumulate ``kappa_numer`` and ``lambda_numer``. When
        ``False``, returns zeros for both.
    log_coeff : jnp.ndarray or None, shape (n_comp, n_mix, 1)
        Optional precomputed GGD normalizing weights from
        :func:`~jamica._ggd.ggd_log_coeff`.
    tile_b : int, default=256
        Tile width along the sample axis (must be a positive power of two).
    return_ll_sum : bool, default=False
        When ``True``, reduce the weighted per-component log-likelihood inside
        each tile and return a scalar sum instead of materializing the full
        ``(n_comp, n_samples)`` ``source_ll`` array.
    ll_acc_dtype : dtype or None, default=None
        Optional accumulation dtype (e.g. ``jnp.float64`` in mixed precision)
        used when ``return_ll_sum=True``.
    compute_ll : bool, default=True
        Whether to compute and return the source log-likelihood output. When
        ``False`` (used by multi-model Pass 2, which already evaluated source
        log-likelihoods in Pass 1), skips the ``log`` and output write and
        returns a zero scalar placeholder.
    interpret : bool, default=False
        Run Pallas in CPU interpreter mode (for testing without a GPU).

    Returns
    -------
    stats7 : tuple of 7 jnp.ndarray, each shape (n_mix, n_comp)
        ``(u_sum, mu_n, mu_d_le2, beta_d_le2, rho_n, kappa_n, lambda_n)``.
    g : jnp.ndarray, shape (n_comp, n_samples)
        Weighted score function.
    source_ll_or_sum : jnp.ndarray
        Per-component log-likelihood of shape ``(n_comp, n_samples)`` when
        ``compute_ll=True`` and ``return_ll_sum=False``, the scalar weighted
        sum of dtype ``ll_acc_dtype`` (default ``y.dtype``) when
        ``compute_ll=True`` and ``return_ll_sum=True``, or a zero scalar
        placeholder when ``compute_ll=False``.
    """
    _validate_rho_mode(rho_mode)
    if tile_b < 1 or (tile_b & (tile_b - 1)) != 0:
        raise ValueError(f"tile_b must be a positive power of two, got {tile_b}")
    if not (HAS_JAX and HAS_PALLAS):
        raise RuntimeError("jax.experimental.pallas is not available in this environment")

    n_comp, n_samples = y.shape
    n_mix = alpha.shape[0]
    dtype = y.dtype
    ll_dtype = _canonical_ll_dtype(dtype, ll_acc_dtype)
    n_tiles = n_samples // tile_b
    n_full = n_tiles * tile_b

    if log_coeff is None:
        log_coeff = ggd_log_coeff(alpha, beta, rho, dtype)

    if n_tiles == 0:
        stats7_fb, g_fb, sll_fb = fused_component_estep(
            y,
            alpha,
            mu,
            beta,
            rho,
            sample_weight,
            rho_mode=rho_mode,
            compute_rho=compute_rho,
            compute_newton=compute_newton,
            log_coeff=log_coeff,
        )
        if not compute_ll:
            return stats7_fb, g_fb, jnp.asarray(0.0, dtype=ll_dtype)
        if return_ll_sum:
            return stats7_fb, g_fb, _reduce_source_ll(sll_fb, sample_weight, ll_dtype)
        return stats7_fb, g_fb, sll_fb

    has_sw = sample_weight is not None
    need_rho_in = rho_mode == "general" or compute_rho

    # Split parameter rows into static (n_comp,) vectors so every BlockSpec
    # has power-of-two shape (1,), (tile_b,), (1, tile_b), or (1, 1).
    mu_cols = tuple(mu[j] for j in range(n_mix))
    beta_cols = tuple(beta[j] for j in range(n_mix))
    rho_cols = tuple(rho[j] for j in range(n_mix)) if need_rho_in else ()
    lc_cols = tuple(log_coeff[:, j, 0] for j in range(n_mix))

    tiny = float(np.finfo(np.dtype(dtype)).tiny)
    eps15 = 1e-15
    eps12 = 1e-12

    def _kernel(*refs):
        idx = 0
        y_ref = refs[idx]
        idx += 1
        sw_ref = None
        if has_sw:
            sw_ref = refs[idx]
            idx += 1
        mu_refs = refs[idx : idx + n_mix]
        idx += n_mix
        beta_refs = refs[idx : idx + n_mix]
        idx += n_mix
        rho_refs = refs[idx : idx + n_mix] if need_rho_in else ()
        if need_rho_in:
            idx += n_mix
        lc_refs = refs[idx : idx + n_mix]
        idx += n_mix

        g_out = refs[idx]
        idx += 1
        sll_out = None
        if compute_ll:
            sll_out = refs[idx]
            idx += 1

        u_sum_outs = refs[idx : idx + n_mix]
        idx += n_mix
        mu_n_outs = refs[idx : idx + n_mix]
        idx += n_mix
        mu_d_outs = refs[idx : idx + n_mix]
        idx += n_mix
        beta_d_outs = refs[idx : idx + n_mix]
        idx += n_mix
        rho_n_outs = refs[idx : idx + n_mix] if compute_rho else ()
        if compute_rho:
            idx += n_mix
        kappa_n_outs = refs[idx : idx + n_mix] if compute_newton else ()
        if compute_newton:
            idx += n_mix
        lambda_n_outs = refs[idx : idx + n_mix] if compute_newton else ()

        y_vec = y_ref[0, :]
        sw_vec = sw_ref[:] if sw_ref is not None else None

        one = jnp.asarray(1.0, dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        neg_one = jnp.asarray(-1.0, dtype=dtype)
        tiny_v = jnp.asarray(tiny, dtype=dtype)
        eps15_v = jnp.asarray(eps15, dtype=dtype)
        eps12_v = jnp.asarray(eps12, dtype=dtype)

        # Pass 1: evaluate per-mixture forward terms in registers.
        y_scaled_list = []
        abs_y_list = []
        log_abs_list = []
        tmpy_list = []
        log_w_list = []
        beta_scalars = []
        rho_scalars = []

        for j in range(n_mix):
            m_j = mu_refs[j][0]
            b_j = beta_refs[j][0]
            r_j = rho_refs[j][0] if need_rho_in else None
            lc_j = lc_refs[j][0]
            beta_scalars.append(b_j)
            rho_scalars.append(r_j)

            ys = b_j * (y_vec - m_j)
            ay = jnp.abs(ys)
            if rho_mode == "laplace":
                tmpy = ay
                la = jnp.log(jnp.maximum(ay, tiny_v)) if compute_rho else None
            elif rho_mode == "gaussian":
                tmpy = ys * ys
                la = jnp.log(jnp.maximum(ay, tiny_v)) if compute_rho else None
            else:
                safe_ay = jnp.maximum(ay, tiny_v)
                la = jnp.log(safe_ay)
                tmpy = jnp.exp(r_j * la)

            lw = lc_j - tmpy
            y_scaled_list.append(ys)
            abs_y_list.append(ay)
            log_abs_list.append(la)
            tmpy_list.append(tmpy)
            log_w_list.append(lw)

        # Pass 2: mixture log-sum-exp and floored responsibilities in registers.
        if n_mix == 1:
            sll_vec = log_w_list[0] if compute_ll else None
            resp_list = [jnp.ones_like(y_vec)]
        else:
            shift = log_w_list[0]
            for j in range(1, n_mix):
                shift = jnp.maximum(shift, log_w_list[j])
            shifted_list = [jnp.exp(log_w_list[j] - shift) for j in range(n_mix)]
            denom = shifted_list[0]
            for j in range(1, n_mix):
                denom = denom + shifted_list[j]
            sll_vec = shift + jnp.log(denom) if compute_ll else None
            raw_resp = [shifted_list[j] / denom + eps15_v for j in range(n_mix)]
            r_sum = raw_resp[0]
            for j in range(1, n_mix):
                r_sum = r_sum + raw_resp[j]
            resp_list = [raw_resp[j] / r_sum for j in range(n_mix)]

        if compute_ll:
            assert sll_out is not None and sll_vec is not None
            if return_ll_sum:
                sll_terms = sll_vec * sw_vec if sw_vec is not None else sll_vec
                if ll_dtype != dtype:
                    sll_terms = sll_terms.astype(ll_dtype)
                sll_out[0, 0] = jnp.sum(sll_terms)
            else:
                sll_out[0, :] = sll_vec

        # Pass 3: weighted score g and tile reductions for M-step statistics.
        g_acc = jnp.zeros_like(y_vec)
        for j in range(n_mix):
            b_j = beta_scalars[j]
            r_j = rho_scalars[j]
            ys = y_scaled_list[j]
            ay = abs_y_list[j]
            la = log_abs_list[j]
            tmpy = tmpy_list[j]
            u = resp_list[j] * sw_vec if sw_vec is not None else resp_list[j]

            u_sum_j = jnp.sum(u)
            u_sum_outs[j][0, 0] = u_sum_j

            if rho_mode == "laplace":
                sign_y = jnp.where(ys >= 0.0, one, neg_one)
                ufp = u * sign_y
                g_acc = g_acc + b_j * ufp
                mu_n_outs[j][0, 0] = jnp.sum(ufp)
                mu_d_outs[j][0, 0] = b_j * jnp.sum(u / jnp.maximum(ay, eps12_v))
                beta_d_outs[j][0, 0] = jnp.sum(u * ay)
                if compute_newton:
                    kappa_n_outs[j][0, 0] = u_sum_j
                    lt = ay - one
                    lambda_n_outs[j][0, 0] = jnp.sum(u * lt * lt)
            elif rho_mode == "gaussian":
                ufp = (two * u) * ys
                g_acc = g_acc + b_j * ufp
                mu_n_outs[j][0, 0] = jnp.sum(ufp)
                mu_d_outs[j][0, 0] = two * b_j * jnp.sum(u * ay / jnp.maximum(ay, eps12_v))
                r_tmpy = two * tmpy
                bd = jnp.sum(u * r_tmpy)
                beta_d_outs[j][0, 0] = bd
                if compute_newton:
                    kappa_n_outs[j][0, 0] = two * bd
                    lt = r_tmpy - one
                    lambda_n_outs[j][0, 0] = jnp.sum(u * lt * lt)
            else:
                safe_ay = jnp.maximum(ay, tiny_v)
                abs_y_rm1 = jnp.where(r_j == one, one, tmpy / safe_ay)
                abs_fp = r_j * abs_y_rm1
                sign_y = jnp.where(ys >= 0.0, one, neg_one)
                fp = sign_y * abs_fp
                ufp = u * fp
                g_acc = g_acc + b_j * ufp
                mu_n_outs[j][0, 0] = jnp.sum(ufp)
                mu_d_outs[j][0, 0] = b_j * jnp.sum(u * abs_fp / jnp.maximum(ay, eps12_v))
                r_tmpy = r_j * tmpy
                beta_d_outs[j][0, 0] = jnp.sum(u * r_tmpy)
                if compute_newton:
                    kappa_n_outs[j][0, 0] = jnp.sum(u * abs_fp * abs_fp)
                    lt = r_tmpy - one
                    lambda_n_outs[j][0, 0] = jnp.sum(u * lt * lt)

            if compute_rho:
                rho_n_outs[j][0, 0] = r_j * jnp.sum(u * tmpy * la)

        g_out[0, :] = g_acc

    # Pass y and sample_weight unsliced; grid (n_comp, n_tiles) reads only the
    # first n_tiles blocks, avoiding a full-array copy when n_samples % tile_b != 0.
    in_args: list[Any] = [y]
    in_specs: list[Any] = [pl.BlockSpec((1, tile_b), lambda c, t: (c, t))]
    if has_sw:
        in_args.append(sample_weight)
        in_specs.append(pl.BlockSpec((tile_b,), lambda c, t: (t,)))
    for grp in (mu_cols, beta_cols, rho_cols, lc_cols):
        for arr in grp:
            in_args.append(arr)
            in_specs.append(pl.BlockSpec((1,), lambda c, t: (c,)))

    n_stat_groups = 4 + int(compute_rho) + 2 * int(compute_newton)
    out_shapes: list[Any] = [jax.ShapeDtypeStruct((n_comp, n_samples), dtype)]
    out_specs: list[Any] = [pl.BlockSpec((1, tile_b), lambda c, t: (c, t))]
    if compute_ll:
        if return_ll_sum:
            out_shapes.append(jax.ShapeDtypeStruct((n_comp, n_tiles), ll_dtype))
            out_specs.append(pl.BlockSpec((1, 1), lambda c, t: (c, t)))
        else:
            out_shapes.append(jax.ShapeDtypeStruct((n_comp, n_samples), dtype))
            out_specs.append(pl.BlockSpec((1, tile_b), lambda c, t: (c, t)))
    out_shapes.extend(
        jax.ShapeDtypeStruct((n_comp, n_tiles), dtype) for _ in range(n_stat_groups * n_mix)
    )
    out_specs.extend(
        pl.BlockSpec((1, 1), lambda c, t: (c, t)) for _ in range(n_stat_groups * n_mix)
    )

    compiler_params = (
        pltriton.CompilerParams() if (not interpret and pltriton is not None) else None
    )
    outs = pl.pallas_call(
        _kernel,
        grid=(n_comp, n_tiles),
        in_specs=in_specs,
        out_shape=out_shapes,
        out_specs=out_specs,
        compiler_params=compiler_params,
        interpret=interpret,
    )(*in_args)

    g_full = outs[0]
    if compute_ll:
        sll_full = jnp.sum(outs[1]) if return_ll_sum else outs[1]
        idx = 2
    else:
        sll_full = jnp.asarray(0.0, dtype=ll_dtype)
        idx = 1

    def _next_stat() -> jnp.ndarray:
        nonlocal idx
        grp = outs[idx : idx + n_mix]
        idx += n_mix
        return jnp.stack([jnp.sum(a, axis=1) for a in grp], axis=0)

    zeros_jc = jnp.zeros((n_mix, n_comp), dtype=dtype)
    u_sum_full = _next_stat()
    mu_n_full = _next_stat()
    mu_d_full = _next_stat()
    beta_d_full = _next_stat()
    rho_n_full = _next_stat() if compute_rho else zeros_jc
    kappa_n_full = _next_stat() if compute_newton else zeros_jc
    lambda_n_full = _next_stat() if compute_newton else zeros_jc
    stats7_full = (
        u_sum_full,
        mu_n_full,
        mu_d_full,
        beta_d_full,
        rho_n_full,
        kappa_n_full,
        lambda_n_full,
    )

    if n_full < n_samples:
        y_tail = y[:, n_full:]
        sw_tail = None if sample_weight is None else sample_weight[n_full:]
        stats7_tail, g_tail, sll_tail = fused_component_estep(
            y_tail,
            alpha,
            mu,
            beta,
            rho,
            sw_tail,
            rho_mode=rho_mode,
            compute_rho=compute_rho,
            compute_newton=compute_newton,
            log_coeff=log_coeff,
        )
        stats7 = tuple(a + b for a, b in zip(stats7_full, stats7_tail, strict=True))
        g = jax.lax.dynamic_update_slice(g_full, g_tail, (0, n_full))
        if not compute_ll:
            sll_out_val = sll_full
        elif return_ll_sum:
            sll_out_val = sll_full + _reduce_source_ll(sll_tail, sw_tail, ll_dtype)
        else:
            sll_out_val = jax.lax.dynamic_update_slice(sll_full, sll_tail, (0, n_full))
        return stats7, g, sll_out_val

    return stats7_full, g_full, sll_full


def pallas_mm_source_loglik(
    y_all: jnp.ndarray,
    alpha_all: jnp.ndarray,
    mu_all: jnp.ndarray,
    beta_all: jnp.ndarray,
    rho_all: jnp.ndarray,
    *,
    rho_mode: str = "general",
    log_coeff_all: jnp.ndarray | None = None,
    tile_b: int = _PALLAS_TILE_B,
    interpret: bool = False,
) -> jnp.ndarray:
    """Register-resident Pallas/Triton Pass 1 for multi-model source log-likelihoods.

    Computes the per-model total source log-likelihood summed over components,
    shape ``(n_models, n_samples)``, matching
    ``jax.vmap(ggd_source_loglik)(y_all, alpha_all, mu_all, beta_all, rho_all)``
    without materializing ``(n_models, n_comp, n_mix, n_samples)`` or
    ``(n_models, n_comp, n_samples)`` tensors in device memory.

    Each ``(model, tile)`` program loops over components inside registers,
    unrolling statically across the mixture axis ``n_mix``, and writes only
    the summed ``(n_models, n_samples)`` result. Any trailing remainder shorter
    than ``tile_b`` is evaluated with :func:`~jamica._ggd.ggd_source_loglik`
    and written in place with :func:`jax.lax.dynamic_update_slice`.
    """
    _validate_rho_mode(rho_mode)
    if tile_b < 1 or (tile_b & (tile_b - 1)) != 0:
        raise ValueError(f"tile_b must be a positive power of two, got {tile_b}")
    if y_all.ndim != 3:
        raise ValueError(f"y_all must be 3D (n_models, n_comp, n_samples), got shape {y_all.shape}")
    if not (HAS_JAX and HAS_PALLAS):
        raise RuntimeError("jax.experimental.pallas is not available in this environment")

    n_models, n_comp, n_samples = y_all.shape
    n_mix = alpha_all.shape[1]
    dtype = y_all.dtype
    n_tiles = n_samples // tile_b
    n_full = n_tiles * tile_b

    if log_coeff_all is None:
        log_coeff_all = jax.vmap(lambda a, b, r: ggd_log_coeff(a, b, r, dtype))(
            alpha_all, beta_all, rho_all
        )

    def _xla_sll(y_slice: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(
            lambda y_h, a_h, m_h, b_h, r_h, lc_h: ggd_source_loglik(
                y_h, a_h, m_h, b_h, r_h, rho_mode=rho_mode, log_coeff=lc_h
            )
        )(y_slice, alpha_all, mu_all, beta_all, rho_all, log_coeff_all)

    if n_tiles == 0:
        return _xla_sll(y_all)

    need_rho = rho_mode == "general"
    tiny = float(np.finfo(np.dtype(dtype)).tiny)

    def _kernel(*refs):
        idx = 0
        y_ref = refs[idx]
        idx += 1
        mu_ref = refs[idx]
        idx += 1
        beta_ref = refs[idx]
        idx += 1
        rho_ref = refs[idx] if need_rho else None
        if need_rho:
            idx += 1
        lc_ref = refs[idx]
        idx += 1
        out_ref = refs[idx]

        m = pl.program_id(0)
        t0 = pl.program_id(1) * tile_b
        tiny_v = jnp.asarray(tiny, dtype=dtype)

        def _body(c, acc):
            y_vec = y_ref[m, c, pl.dslice(t0, tile_b)]
            log_w_list = []
            for j in range(n_mix):
                m_j = mu_ref[m, j, c]
                b_j = beta_ref[m, j, c]
                lc_j = lc_ref[m, c, j, 0]
                ys = b_j * (y_vec - m_j)
                if rho_mode == "laplace":
                    tmpy = jnp.abs(ys)
                elif rho_mode == "gaussian":
                    tmpy = ys * ys
                else:
                    assert rho_ref is not None
                    r_j = rho_ref[m, j, c]
                    safe_ay = jnp.maximum(jnp.abs(ys), tiny_v)
                    tmpy = jnp.exp(r_j * jnp.log(safe_ay))
                log_w_list.append(lc_j - tmpy)

            if n_mix == 1:
                comp_ll = log_w_list[0]
            else:
                shift = log_w_list[0]
                for j in range(1, n_mix):
                    shift = jnp.maximum(shift, log_w_list[j])
                denom = jnp.exp(log_w_list[0] - shift)
                for j in range(1, n_mix):
                    denom = denom + jnp.exp(log_w_list[j] - shift)
                comp_ll = shift + jnp.log(denom)
            return acc + comp_ll

        acc0 = jnp.zeros((tile_b,), dtype=dtype)
        out_ref[m, pl.dslice(t0, tile_b)] = jax.lax.fori_loop(0, n_comp, _body, acc0)

    # Pass y_all unsliced; grid (n_models, n_tiles) reads only the first n_tiles
    # blocks, avoiding a full-array copy when n_samples % tile_b != 0.
    in_args: list[Any] = [y_all, mu_all, beta_all]
    if need_rho:
        in_args.append(rho_all)
    in_args.append(log_coeff_all)

    compiler_params = (
        pltriton.CompilerParams() if (not interpret and pltriton is not None) else None
    )
    src_ll_full = pl.pallas_call(
        _kernel,
        grid=(n_models, n_tiles),
        out_shape=jax.ShapeDtypeStruct((n_models, n_samples), dtype),
        compiler_params=compiler_params,
        interpret=interpret,
    )(*in_args)

    if n_full < n_samples:
        sll_tail = _xla_sll(y_all[:, :, n_full:])
        return jax.lax.dynamic_update_slice(src_ll_full, sll_tail, (0, n_full))

    return src_ll_full


def pallas_mm_weighted_estep(
    y_all: jnp.ndarray,
    alpha_all: jnp.ndarray,
    mu_all: jnp.ndarray,
    beta_all: jnp.ndarray,
    rho_all: jnp.ndarray,
    model_weights: jnp.ndarray,
    *,
    rho_mode: str = "general",
    compute_rho: bool = True,
    compute_newton: bool = True,
    log_coeff_all: jnp.ndarray | None = None,
    tile_b: int = _PALLAS_TILE_B,
    interpret: bool = False,
) -> tuple[tuple[jnp.ndarray, ...], jnp.ndarray]:
    """Register-resident Pallas/Triton Pass 2 for multi-model E-step stats and score ``g``.

    Vmaps :func:`pallas_fused_component_estep` (with ``compute_ll=False``) over
    the leading model axis so Triton launches a single
    ``(n_models, n_comp, n_tiles)`` kernel without materializing
    ``(n_models, n_comp, n_mix, n_samples)`` intermediates in device memory.
    """
    dtype = y_all.dtype
    if log_coeff_all is None:
        log_coeff_all = jax.vmap(lambda a, b, r: ggd_log_coeff(a, b, r, dtype))(
            alpha_all, beta_all, rho_all
        )

    def _one_model(y_h, a_h, m_h, b_h, r_h, lc_h, w_h):
        stats7, g, _ = pallas_fused_component_estep(
            y_h,
            a_h,
            m_h,
            b_h,
            r_h,
            w_h,
            rho_mode=rho_mode,
            compute_rho=compute_rho,
            compute_newton=compute_newton,
            log_coeff=lc_h,
            tile_b=tile_b,
            compute_ll=False,
            interpret=interpret,
        )
        return stats7, g

    return jax.vmap(_one_model)(
        y_all, alpha_all, mu_all, beta_all, rho_all, log_coeff_all, model_weights
    )
