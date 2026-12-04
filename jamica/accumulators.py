"""Chunked E-step accumulators for CPU memory scalability.

The AMICA E-step materializes (n_comp, n_samples) tensors for y, g,
responsibilities, u*fp etc. On real EEG this exceeds RAM on CPU nodes.

Every quantity the M-step needs is a *sample sum* along the time axis
(verified in the audit trace). Splitting the time axis into chunks,
accumulating partial sums, and dividing by the total sample count once
at the end is an algebraic identity — identical fixed point to full-batch
within O(eps*T) float64 rounding.

This module provides the chunk-level accumulator. The outer loop in
solver.py sums the accumulators across chunks and hands the totals to
the M-step.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

from ._ggd import fused_component_estep, ggd_log_coeff
from ._pallas_ggd import array_is_on_gpu, can_use_pallas_estep, pallas_fused_component_estep
from .backend import HAS_JAX, jax, jnp
from .likelihood import compute_log_det_W


class ChunkStats(NamedTuple):
    """Sufficient statistics accumulated for one time-chunk.

    All fields are sums (not means) — the outer loop divides by the
    total n_samples AFTER summing all chunk contributions.

    Shapes reference n_comp = number of components, n_mix = num_mix_comps.
    """

    gy_partial: jnp.ndarray  # (n_comp, n_comp)  = g_chunk @ y_chunk.T
    sigma2_partial: jnp.ndarray  # (n_comp,)         = sum(y^2, axis=time)
    data_sum: jnp.ndarray  # (n_comp,)         = sum(data_white_chunk, axis=time) [for c update]

    resp_sum: jnp.ndarray  # (n_mix, n_comp)   = sum(resp, axis=time) [for alpha]

    mu_numer: jnp.ndarray  # (n_mix, n_comp)   = sum(u*fp)
    mu_denom_le2: jnp.ndarray  # (n_mix, n_comp)   = sum(u*fp / y_scaled)

    beta_denom_le2: jnp.ndarray  # (n_mix, n_comp)   = sum(u*fp * y_scaled)

    rho_numer: jnp.ndarray  # (n_mix, n_comp)   = sum(u * |y|^rho * rho*log|y|)

    kappa_numer: jnp.ndarray  # (n_mix, n_comp)   = sum(u * fp^2)
    lambda_numer: jnp.ndarray  # (n_mix, n_comp)   = sum(u * (fp*y_scaled - 1)^2)

    ll_sum: jnp.ndarray  # scalar            = sum of per-sample source_ll
    n_chunk: jnp.ndarray  # scalar            = y_chunk.shape[1]


@partial(
    jax.jit,
    static_argnames=(
        "rho_mode",
        "compute_rho",
        "compute_newton",
        "compute_data_sum",
        "acc_dtype",
        "estep",
    ),
)
def _compute_chunk_stats_jit(
    data_chunk: jnp.ndarray,
    W: jnp.ndarray,
    alpha: jnp.ndarray,
    mu: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    log_det_sphere: float,
    sample_weight: jnp.ndarray | None = None,
    *,
    rho_mode: str = "general",
    compute_rho: bool = True,
    compute_newton: bool = True,
    compute_data_sum: bool = True,
    log_det_W: jnp.ndarray | None = None,
    log_coeff: jnp.ndarray | None = None,
    acc_dtype=None,
    estep: str = "auto",
) -> ChunkStats:
    """JIT-compiled implementation of :func:`compute_chunk_stats`."""
    n_comp = W.shape[0]
    n_chunk = data_chunk.shape[1]
    dtype = W.dtype
    # Force IEEE float32 (not 10-bit TF32) on GPU matmuls in mixed mode
    # (float32 E-step, float64 accumulation) so E-step projections and g @ y.T
    # preserve full 24-bit mantissa precision.
    dot_kwargs = (
        {"precision": jax.lax.Precision.HIGHEST}
        if (HAS_JAX and acc_dtype is not None and jnp.dtype(acc_dtype) != dtype)
        else {}
    )

    # Sources
    y = jnp.dot(W, data_chunk, **dot_kwargs)  # (n_comp, n_chunk)

    # Per-sample good-mask weighting for sample rejection (M=1). sample_weight is
    # None on the validated no-rejection path -> the None branch is taken at trace
    # time, so that graph is byte-identical to the original.
    if compute_newton:
        sigma2_partial = (
            jnp.sum(y * y, axis=1)
            if sample_weight is None
            else jnp.sum(sample_weight * y * y, axis=1)
        )
    else:
        sigma2_partial = jnp.zeros((n_comp,), dtype=dtype)

    if compute_data_sum:
        if sample_weight is None:
            data_terms = data_chunk if acc_dtype is None else data_chunk.astype(acc_dtype)
        else:
            data_terms = sample_weight * data_chunk
            if acc_dtype is not None:
                data_terms = data_terms.astype(acc_dtype)
        data_sum = jnp.sum(data_terms, axis=1)
    else:
        data_sum = jnp.zeros((n_comp,), dtype=dtype)

    # Single fused E-step pass: under estep="auto" on GPU, use the register-resident
    # Pallas/Triton kernel (accumulating per-tile source LL directly without writing
    # an (n_comp, n_chunk) tensor); under estep="fused" or on CPU/NumPy, use the
    # vectorized XLA path.
    ldW = compute_log_det_W(W) if log_det_W is None else log_det_W
    if sample_weight is None:
        n_eff = jnp.asarray(n_chunk, dtype=jnp.float64)
    else:
        sw_sum = sample_weight if acc_dtype is None else sample_weight.astype(acc_dtype)
        n_eff = jnp.sum(sw_sum).astype(jnp.float64)

    if can_use_pallas_estep(y, alpha.shape[0], estep=estep):
        (
            (u_sum, mu_n, mu_d_le2, beta_d_le2, rho_n, kappa_n, lambda_n),
            g,
            source_ll_sum,
        ) = pallas_fused_component_estep(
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
            return_ll_sum=True,
            ll_acc_dtype=acc_dtype,
        )
        gy_partial = jnp.dot(g, y.T, **dot_kwargs)  # (n_comp, n_comp)
        ll_sum = source_ll_sum + n_eff * (ldW + log_det_sphere)
    else:
        (
            (u_sum, mu_n, mu_d_le2, beta_d_le2, rho_n, kappa_n, lambda_n),
            g,
            source_ll_per_comp,
        ) = fused_component_estep(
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

        # Natural-gradient numerator (sum over time — NOT mean yet)
        gy_partial = jnp.dot(g, y.T, **dot_kwargs)  # (n_comp, n_comp)

        # Per-sample log-likelihood sum: fold constant (log_det_W + log_det_sphere)
        # once per chunk instead of adding it to every sample.
        source_ll = jnp.sum(source_ll_per_comp, axis=0)  # (n_chunk,)
        if sample_weight is None:
            ll_terms = source_ll if acc_dtype is None else source_ll.astype(acc_dtype)
        else:
            ll_terms = sample_weight * source_ll
            if acc_dtype is not None:
                ll_terms = ll_terms.astype(acc_dtype)
        ll_sum = jnp.sum(ll_terms) + n_eff * (ldW + log_det_sphere)

    return ChunkStats(
        gy_partial=gy_partial,
        sigma2_partial=sigma2_partial,
        data_sum=data_sum,
        resp_sum=u_sum,
        mu_numer=mu_n,
        mu_denom_le2=mu_d_le2,
        beta_denom_le2=beta_d_le2,
        rho_numer=rho_n,
        kappa_numer=kappa_n,
        lambda_numer=lambda_n,
        ll_sum=ll_sum,
        n_chunk=n_eff,
    )


def compute_chunk_stats(
    data_chunk: jnp.ndarray,
    W: jnp.ndarray,
    alpha: jnp.ndarray,
    mu: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    log_det_sphere: float,
    sample_weight: jnp.ndarray | None = None,
    *,
    rho_mode: str = "general",
    compute_rho: bool = True,
    compute_newton: bool = True,
    compute_data_sum: bool = True,
    log_det_W: jnp.ndarray | None = None,
    log_coeff: jnp.ndarray | None = None,
    acc_dtype=None,
    estep: str = "auto",
) -> ChunkStats:
    """Compute all sufficient statistics for one time-chunk.

    Parameters
    ----------
    data_chunk : jnp.ndarray, shape (n_comp, n_chunk)
        The pre-centered chunk slice of data (data_white - c).
    W : jnp.ndarray, shape (n_comp, n_comp)
        Unmixing matrix.
    alpha : jnp.ndarray, shape (n_mix, n_comp)
        Mixture weights.
    mu : jnp.ndarray, shape (n_mix, n_comp)
        Mixture centers.
    beta : jnp.ndarray, shape (n_mix, n_comp)
        Mixture scales.
    rho : jnp.ndarray, shape (n_mix, n_comp)
        Mixture shape parameters.
    log_det_sphere : float
        Log determinant of the sphering matrix, added to per-sample LL.
    sample_weight : jnp.ndarray or None, shape (n_chunk,)
        Optional 0/1 mask for likelihood-based sample rejection.
    rho_mode : {"general", "laplace", "gaussian"}, default="general"
        Static shape specialization when ``rho`` is fixed.
    compute_rho : bool, default=True
        Whether to accumulate ``rho_numer``.
    compute_newton : bool, default=True
        Whether to accumulate ``sigma2_partial``, ``kappa_numer``, and
        ``lambda_numer``.
    compute_data_sum : bool, default=True
        Whether to accumulate ``data_sum`` for this chunk.
    log_det_W : jnp.ndarray or None
        Optional precomputed ``log |det(W)|`` hoisted outside a block loop.
    log_coeff : jnp.ndarray or None, shape (n_comp, n_mix, 1)
        Optional precomputed GGD log normalizing weights from
        :func:`~jamica._ggd.ggd_log_coeff`.
    acc_dtype : dtype or None, default=None
        Optional higher precision dtype (e.g. ``jnp.float64`` in mixed mode)
        used when summing per-sample log-likelihoods, sample weights, and
        ``data_sum`` so within-chunk summation does not quantize at
        ``float32`` precision.
    estep : {"auto", "fused", "classic"}, default="auto"
        E-step implementation selector. ``"auto"`` allows dispatching to the
        GPU kernel when ``data_chunk`` resides on a GPU and is eligible;
        ``"fused"`` (or ``"classic"``) always uses the XLA fused E-step.
        When traced inside a caller's own ``jax.jit``, the device check sees
        only a tracer and falls back to the default device; pass
        ``estep="fused"`` or set ``jax.default_device`` explicitly to control
        dispatch.

    Returns
    -------
    stats : ChunkStats
        Sufficient statistics with all partial sums (not divided by n).
    """
    ref_arr = (
        data_chunk
        if (
            HAS_JAX
            and isinstance(data_chunk, jax.Array)
            and not isinstance(data_chunk, jax.core.Tracer)
        )
        else W
    )
    eff_estep = "fused" if (estep == "auto" and not array_is_on_gpu(ref_arr)) else estep
    return _compute_chunk_stats_jit(
        data_chunk,
        W,
        alpha,
        mu,
        beta,
        rho,
        log_det_sphere,
        sample_weight,
        rho_mode=rho_mode,
        compute_rho=compute_rho,
        compute_newton=compute_newton,
        compute_data_sum=compute_data_sum,
        log_det_W=log_det_W,
        log_coeff=log_coeff,
        acc_dtype=acc_dtype,
        estep=eff_estep,
    )


def zero_stats(n_comp: int, n_mix: int, dtype=jnp.float64) -> ChunkStats:
    """Zero-initialized accumulator matching the ChunkStats shapes.

    Parameters
    ----------
    n_comp : int
        Number of components.
    n_mix : int
        Number of mixture components.
    dtype : jnp.dtype, optional
        Data type for the arrays. Default is jnp.float64.

    Returns
    -------
    stats : ChunkStats
        Zero-initialized chunk statistics.
    """
    z_cc = jnp.zeros((n_comp, n_comp), dtype=dtype)
    z_c = jnp.zeros((n_comp,), dtype=dtype)
    z_mc = jnp.zeros((n_mix, n_comp), dtype=dtype)
    z_s = jnp.asarray(0.0, dtype=dtype)
    return ChunkStats(
        gy_partial=z_cc,
        sigma2_partial=z_c,
        data_sum=z_c,
        resp_sum=z_mc,
        mu_numer=z_mc,
        mu_denom_le2=z_mc,
        beta_denom_le2=z_mc,
        rho_numer=z_mc,
        kappa_numer=z_mc,
        lambda_numer=z_mc,
        ll_sum=z_s,
        n_chunk=z_s,
    )


def add_stats(a: ChunkStats, b: ChunkStats) -> ChunkStats:
    """Element-wise sum of two ChunkStats (for accumulating across chunks).

    Parameters
    ----------
    a : ChunkStats
        First chunk statistics.
    b : ChunkStats
        Second chunk statistics.

    Returns
    -------
    stats : ChunkStats
        The element-wise sum of `a` and `b`.
    """
    return ChunkStats(*(getattr(a, f) + getattr(b, f) for f in ChunkStats._fields))


def _cast_stats(stats: ChunkStats, dtype) -> ChunkStats:
    """Cast every field of ``ChunkStats`` to ``dtype``."""
    return ChunkStats(*(jnp.asarray(getattr(stats, f), dtype=dtype) for f in ChunkStats._fields))


_WEIGHTED_DATA_SUM_BLOCK = 4096


def _weighted_data_sum(
    data_white: jnp.ndarray,
    sample_weight: jnp.ndarray,
    block_size: int | None,
    out_dtype,
) -> jnp.ndarray:
    """Sum ``sample_weight[t] * data_white[:, t]`` in ``out_dtype``, blocked over time.

    When unblocked (``block_size is None`` or ``block_size >= n_samples``),
    falls back to an internal block size of ``_WEIGHTED_DATA_SUM_BLOCK`` so
    casting to ``out_dtype`` avoids a transient full-recording copy; explicit
    chunk sizes smaller than ``n_samples`` are preserved as-is.
    """
    n_comp, n_samples = data_white.shape
    if block_size is None or block_size >= n_samples:
        eff_block = _WEIGHTED_DATA_SUM_BLOCK
    else:
        eff_block = block_size
    if eff_block >= n_samples:
        return jnp.dot(data_white.astype(out_dtype), sample_weight.astype(out_dtype))

    def _block_dot(start, size):
        if HAS_JAX:
            x_blk = jax.lax.dynamic_slice(data_white, (0, start), (n_comp, size))
            w_blk = jax.lax.dynamic_slice(sample_weight, (start,), (size,))
        else:
            x_blk = data_white[:, start : start + size]
            w_blk = sample_weight[start : start + size]
        return jnp.dot(x_blk.astype(out_dtype), w_blk.astype(out_dtype))

    n_full = n_samples // eff_block
    tail = n_samples - n_full * eff_block
    acc = _block_dot(0, eff_block)
    if HAS_JAX:
        acc = jax.lax.fori_loop(
            1,
            n_full,
            lambda k, s: s + _block_dot(k * eff_block, eff_block),
            acc,
        )
    else:
        for k in range(1, n_full):
            acc = acc + _block_dot(k * eff_block, eff_block)
    if tail:
        acc = acc + _block_dot(n_full * eff_block, tail)
    return acc


def accumulate_stats(
    data_white: jnp.ndarray,
    c: jnp.ndarray,
    W: jnp.ndarray,
    alpha: jnp.ndarray,
    mu: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    log_det_sphere: float,
    sample_weight: jnp.ndarray | None = None,
    block_size: int | None = None,
    *,
    rho_mode: str = "general",
    compute_rho: bool = True,
    compute_newton: bool = True,
    compute_data_sum: bool = True,
    estep_dtype=None,
    estep: str = "auto",
    parallel_blocks: int = 1,
) -> ChunkStats:
    """Accumulate the E-step statistics, optionally blocking the time axis.

    The E-step's temporaries are ``(n_comp, n_mix, n_chunk)`` tensors -- measured
    at 8160 bytes per sample for ``n_comp=30, n_mix=3``, or about eleven such
    tensors live at once -- so at full batch they scale with the *recording* and
    dominate the peak. ``block_size`` bounds them by the block instead, which is
    what makes peak memory independent of recording length.

    The loop is a ``fori_loop`` rather than a Python loop so the whole
    accumulation stays inside the caller's traced graph: one compiled program and
    one dispatch per iteration, instead of one per block. ``_amica_step_chunked``
    pays that per-block dispatch; this does not.

    ``block_size=None`` (or a block at least as large as the recording) takes the
    unblocked path, whose graph is unchanged from the original full-batch call --
    so the default remains bit-for-bit what it was.

    With a block size, the partial sums are formed over the same blocks in the
    same order as ``_amica_step_chunked`` at the same ``chunk_size``, so the two
    agree bit-for-bit rather than merely to tolerance. Against *full batch* the
    sums are reordered, so they agree only to float64 rounding (~1e-13 relative).

    Parameters
    ----------
    data_white : jnp.ndarray, shape (n_comp, n_samples)
        Whitened data. Centering by ``c`` happens per block, so the centered copy
        is never materialized at full size.
    c : jnp.ndarray, shape (n_comp,)
        Per-component offset subtracted from the data before the E-step.
    block_size : int or None
        Samples per block. None or >= n_samples means a single unblocked pass.
    rho_mode : {"general", "laplace", "gaussian"}, default="general"
        Static shape specialization when ``rho`` is fixed.
    compute_rho : bool, default=True
        Whether to accumulate ``rho_numer``.
    compute_newton : bool, default=True
        Whether to accumulate Newton curvature statistics.
    compute_data_sum : bool, default=True
        Whether to accumulate ``data_sum`` per block.
    estep_dtype : dtype or None, default=None
        Optional compute dtype for per-chunk E-step evaluation (e.g.
        ``jnp.float32`` with ``W.dtype == jnp.float64`` for mixed precision).
        When different from ``W.dtype``, per-block sufficient statistics are
        cast up to ``W.dtype`` before cross-block accumulation and the exact
        ``log_det_W + log_det_sphere`` offset is added once in ``W.dtype``.
    estep : {"auto", "fused", "classic"}, default="auto"
        E-step implementation selector forwarded to :func:`compute_chunk_stats`.
        When traced inside a caller's own ``jax.jit``, the device check sees
        only a tracer and falls back to the default device; pass
        ``estep="fused"`` or set ``jax.default_device`` explicitly to control
        dispatch.

    Returns
    -------
    totals : ChunkStats
        Sufficient statistics summed over the whole recording.
    """
    n_samples = data_white.shape[1]
    n_comp = W.shape[0]
    acc_dtype = W.dtype
    e_dtype = acc_dtype if estep_dtype is None else jnp.dtype(estep_dtype)
    mixed = e_dtype != acc_dtype
    ref_arr = (
        data_white
        if (
            HAS_JAX
            and isinstance(data_white, jax.Array)
            and not isinstance(data_white, jax.core.Tracer)
        )
        else W
    )
    eff_estep = "fused" if (estep == "auto" and not array_is_on_gpu(ref_arr)) else estep

    if not mixed and (block_size is None or block_size >= n_samples):
        return compute_chunk_stats(
            data_white - c[:, None],
            W,
            alpha,
            mu,
            beta,
            rho,
            log_det_sphere,
            sample_weight,
            rho_mode=rho_mode,
            compute_rho=compute_rho,
            compute_newton=compute_newton,
            compute_data_sum=compute_data_sum,
            estep=eff_estep,
        )

    # Hoist block-invariant quantities outside fori_loop (one slogdet + gammaln
    # per iteration instead of once per block).
    log_det_W = compute_log_det_W(W)
    if mixed:
        data_e = data_white if data_white.dtype == e_dtype else data_white.astype(e_dtype)
        sw_e = (
            None
            if sample_weight is None
            else (
                sample_weight if sample_weight.dtype == e_dtype else sample_weight.astype(e_dtype)
            )
        )
        c_e = c.astype(e_dtype)
        W_e = W.astype(e_dtype)
        alpha_e = alpha.astype(e_dtype)
        mu_e = mu.astype(e_dtype)
        beta_e = beta.astype(e_dtype)
        rho_e = rho.astype(e_dtype)
        log_coeff_e = ggd_log_coeff(alpha_e, beta_e, rho_e, e_dtype)
        chunk_ldW = jnp.asarray(0.0, dtype=e_dtype)
    else:
        data_e, sw_e = data_white, sample_weight
        c_e, W_e, alpha_e, mu_e, beta_e, rho_e = c, W, alpha, mu, beta, rho
        log_coeff_e = ggd_log_coeff(alpha, beta, rho, acc_dtype)
        chunk_ldW = log_det_W

    if block_size is None or block_size >= n_samples:
        totals = _cast_stats(
            compute_chunk_stats(
                data_e - c_e[:, None],
                W_e,
                alpha_e,
                mu_e,
                beta_e,
                rho_e,
                0.0,
                sw_e,
                rho_mode=rho_mode,
                compute_rho=compute_rho,
                compute_newton=compute_newton,
                compute_data_sum=compute_data_sum,
                log_det_W=chunk_ldW,
                log_coeff=log_coeff_e,
                acc_dtype=acc_dtype,
                estep=eff_estep,
            ),
            acc_dtype,
        )
        return totals._replace(ll_sum=totals.ll_sum + totals.n_chunk * (log_det_W + log_det_sphere))

    # Under JAX the block offset is a traced value inside fori_loop, so the
    # slices have to be dynamic. On the NumPy backend the offset is an ordinary
    # int and plain slicing is both valid and clearer -- and lax.dynamic_slice
    # is not part of that backend's shim.
    def _cols(arr, start, size):
        if HAS_JAX:
            return jax.lax.dynamic_slice(arr, (0, start), (n_comp, size))
        return arr[:, start : start + size]

    def _elems(arr, start, size):
        if HAS_JAX:
            return jax.lax.dynamic_slice(arr, (start,), (size,))
        return arr[start : start + size]

    def _chunk_stats_from_centered(chunk, w):
        stats = compute_chunk_stats(
            chunk,
            W_e,
            alpha_e,
            mu_e,
            beta_e,
            rho_e,
            0.0 if mixed else log_det_sphere,
            w,
            rho_mode=rho_mode,
            compute_rho=compute_rho,
            compute_newton=compute_newton,
            compute_data_sum=compute_data_sum,
            log_det_W=chunk_ldW,
            log_coeff=log_coeff_e,
            acc_dtype=acc_dtype if mixed else None,
            estep=eff_estep,
        )
        return _cast_stats(stats, acc_dtype) if mixed else stats

    def block_stats(start, size):
        chunk = _cols(data_e, start, size) - c_e[:, None]
        w = None if sw_e is None else _elems(sw_e, start, size)
        return _chunk_stats_from_centered(chunk, w)

    use_vmap_blocks = (
        HAS_JAX
        and parallel_blocks > 1
        and not array_is_on_gpu(ref_arr)
        and n_samples >= parallel_blocks * block_size
    )
    if use_vmap_blocks:
        super_size = parallel_blocks * block_size
        n_super = n_samples // super_size
        rem = n_samples - n_super * super_size
        rem_full = rem // block_size
        tail = rem - rem_full * block_size

        def super_block_stats(start):
            raw_super = _cols(data_e, start, super_size)
            chunks = (
                raw_super.reshape(n_comp, parallel_blocks, block_size).transpose(1, 0, 2)
                - c_e[None, :, None]
            )
            if sw_e is None:
                p_stats = jax.vmap(lambda ch: _chunk_stats_from_centered(ch, None))(chunks)
            else:
                ws = _elems(sw_e, start, super_size).reshape(parallel_blocks, block_size)
                p_stats = jax.vmap(_chunk_stats_from_centered)(chunks, ws)
            return jax.tree.map(lambda x: jnp.sum(x, axis=0), p_stats)

        totals = super_block_stats(0)
        if n_super > 1:
            totals = jax.lax.fori_loop(
                1,
                n_super,
                lambda k, acc: add_stats(acc, super_block_stats(k * super_size)),
                totals,
            )
        if rem_full > 0:
            rem_start = n_super * super_size
            totals = jax.lax.fori_loop(
                0,
                rem_full,
                lambda k, acc: add_stats(acc, block_stats(rem_start + k * block_size, block_size)),
                totals,
            )
        if tail:
            totals = add_stats(totals, block_stats(n_super * super_size + rem_full * block_size, tail))
        if mixed:
            totals = totals._replace(
                ll_sum=totals.ll_sum + totals.n_chunk * (log_det_W + log_det_sphere)
            )
        return totals

    n_full = n_samples // block_size
    tail = n_samples - n_full * block_size

    # Seed the carry with a real block rather than zero_stats: fori_loop requires
    # the carry to match the body's output exactly, and some ChunkStats fields
    # (ll_sum, n_chunk) are float64 regardless of the compute dtype, which a
    # dtype-parameterized zero would get wrong in float32 mode. Summing from
    # block 0 is also what zero_stats + block 0 gives, exactly.
    totals = block_stats(0, block_size)
    if HAS_JAX:
        totals = jax.lax.fori_loop(
            1,
            n_full,
            lambda k, acc: add_stats(acc, block_stats(k * block_size, block_size)),
            totals,
        )
    else:
        # No traced graph to stay inside, so a Python loop performs exactly the
        # same operations in the same order. fori_loop exists to keep the
        # accumulation in one XLA program; without a program it buys nothing.
        for k in range(1, n_full):
            totals = add_stats(totals, block_stats(k * block_size, block_size))
    if tail:
        totals = add_stats(totals, block_stats(n_full * block_size, tail))
    if mixed:
        totals = totals._replace(
            ll_sum=totals.ll_sum + totals.n_chunk * (log_det_W + log_det_sphere)
        )
    return totals


def accumulate_stats_sharded(
    data_white: jnp.ndarray,
    data_rem: jnp.ndarray | None,
    c: jnp.ndarray,
    W: jnp.ndarray,
    alpha: jnp.ndarray,
    mu: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    log_det_sphere: float,
    sample_weight: jnp.ndarray | None = None,
    sample_weight_rem: jnp.ndarray | None = None,
    block_size: int | None = None,
    *,
    mesh,
    rho_mode: str = "general",
    compute_rho: bool = True,
    compute_newton: bool = True,
    compute_data_sum: bool = True,
    estep_dtype=None,
    estep: str = "fused",
) -> ChunkStats:
    """Shard time-axis blocks over JAX host CPU devices with ``shard_map`` + ``psum``.

    Each host CPU device runs an independent sequential ``accumulate_stats`` over
    its local shard with per-device block size ``block_size`` (avoiding intra-block
    cross-core synchronization), followed by a single ``jax.lax.psum`` over the
    small ``ChunkStats`` tuple (~44 KiB at ``C=64, K=3``). Any ``N % P`` trailing
    samples in ``data_rem`` are accumulated outside the shard map without padding.
    """
    from jax.sharding import PartitionSpec

    p_rep = PartitionSpec()
    p_time_2d = PartitionSpec(None, "t")
    p_time_1d = PartitionSpec("t")

    if sample_weight is None:
        def _local_acc(dw_loc, c_, W_, a_, m_, b_, r_):
            local_totals = accumulate_stats(
                dw_loc,
                c_,
                W_,
                a_,
                m_,
                b_,
                r_,
                log_det_sphere,
                None,
                block_size,
                rho_mode=rho_mode,
                compute_rho=compute_rho,
                compute_newton=compute_newton,
                compute_data_sum=compute_data_sum,
                estep_dtype=estep_dtype,
                estep=estep,
                parallel_blocks=1,
            )
            return jax.lax.psum(local_totals, axis_name="t")

        totals = jax.shard_map(
            _local_acc,
            mesh=mesh,
            in_specs=(p_time_2d, p_rep, p_rep, p_rep, p_rep, p_rep, p_rep),
            out_specs=p_rep,
        )(data_white, c, W, alpha, mu, beta, rho)
    else:
        def _local_acc_w(dw_loc, sw_loc, c_, W_, a_, m_, b_, r_):
            local_totals = accumulate_stats(
                dw_loc,
                c_,
                W_,
                a_,
                m_,
                b_,
                r_,
                log_det_sphere,
                sw_loc,
                block_size,
                rho_mode=rho_mode,
                compute_rho=compute_rho,
                compute_newton=compute_newton,
                compute_data_sum=compute_data_sum,
                estep_dtype=estep_dtype,
                estep=estep,
                parallel_blocks=1,
            )
            return jax.lax.psum(local_totals, axis_name="t")

        totals = jax.shard_map(
            _local_acc_w,
            mesh=mesh,
            in_specs=(p_time_2d, p_time_1d, p_rep, p_rep, p_rep, p_rep, p_rep, p_rep),
            out_specs=p_rep,
        )(data_white, sample_weight, c, W, alpha, mu, beta, rho)

    if data_rem is not None:
        rem_totals = accumulate_stats(
            data_rem,
            c,
            W,
            alpha,
            mu,
            beta,
            rho,
            log_det_sphere,
            sample_weight_rem,
            None,
            rho_mode=rho_mode,
            compute_rho=compute_rho,
            compute_newton=compute_newton,
            compute_data_sum=compute_data_sum,
            estep_dtype=estep_dtype,
            estep=estep,
            parallel_blocks=1,
        )
        totals = add_stats(totals, rem_totals)

    return totals
