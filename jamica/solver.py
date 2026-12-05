"""Main AMICA solver class using JAX/NumPy."""

from __future__ import annotations

import json
import logging
import time
import warnings
from collections import namedtuple
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from ._ggd import resolve_rho_mode
from ._pallas_ggd import (
    _PALLAS_TILE_B,
    array_is_on_gpu,
    pallas_estep_eligible_for_shape,
)
from ._schedule import (
    ScheduleConfig,
    ScheduleState,
    advance_schedule,
    compute_grad_norm,
    keep_old_unless,
    make_initial_schedule_state,
    make_schedule_config,
    newton_active,
    rejection_due,
    select_schedule,
)
from .backend import HAS_JAX, jax, jnp
from .config import AmicaConfig
from .exceptions import JamicaConvergenceWarning
from .likelihood import (
    compute_log_det_W,
    compute_total_loglikelihood,
)
from .pdf import (
    compute_all_scores,
    compute_source_loglikelihood,
)
from .preprocessing import (
    preprocess_data,
)
from .updates import (
    _rescale_columns,
    _update_A_W,
    apply_full_newton_correction,
    compute_newton_terms,
    update_all_pdf_params,
)

logger = logging.getLogger(__name__)

RandomStateLike = int | np.integer | np.random.RandomState | np.random.Generator | None


def _validate_random_state(random_state: RandomStateLike) -> None:
    """Validate the supported NumPy random-state forms without consuming them."""
    if random_state is None or isinstance(
        random_state, (np.random.RandomState, np.random.Generator)
    ):
        return
    if isinstance(random_state, bool) or not isinstance(random_state, (int, np.integer)):
        raise TypeError(
            "random_state must be a non-negative int, numpy.random.RandomState, "
            "numpy.random.Generator, or None"
        )
    if int(random_state) < 0:
        raise ValueError("random_state must be a non-negative int")


def _numpy_rng(random_state: RandomStateLike) -> np.random.RandomState | np.random.Generator:
    """Return an RNG while preserving integer-seed and stateful-object semantics."""
    _validate_random_state(random_state)
    if isinstance(random_state, (np.random.RandomState, np.random.Generator)):
        return random_state
    # This is the initialization path JAMICA has historically used for integer
    # seeds. Keep it unchanged so existing seeded fits remain reproducible.
    return np.random.default_rng(random_state)


# Lightweight namedtuple to pass config parameters into the JIT-compiled step.
# Defined at the module level to avoid re-registering a new type on every JIT trace.
ParamConfig = namedtuple(
    "ParamConfig",
    [
        "invsigmin",
        "invsigmax",
        "minrho",
        "maxrho",
        "update_alpha",
        "update_mu",
        "update_beta",
        "update_rho",
        "rholrate",
    ],
)


def _reject_threshold(sample_lls, good_mask, rejsig):
    """Fortran-faithful one-sided likelihood-rejection threshold (amica17 ``reject_data``).

    Computes the mean and (population, ddof=0) std of the per-sample log-likelihood
    over the **current good samples only**, then rejects samples whose LL is below
    ``mean - rejsig*std``. The returned mask is the cumulative-AND of the prior mask
    with the keep test, so a once-rejected sample is **never re-accepted** — matching
    the monotone behavior of Fortran AMICA 1.7 (its ``reject_data`` loop iterates only
    the current good indices and only ever flips ``gooddata`` to false).

    Parameters
    ----------
    sample_lls : np.ndarray, shape (n_samples,)
        Per-sample total log-likelihood, evaluated over all samples.
    good_mask : np.ndarray of bool, shape (n_samples,)
        Current good-sample mask (True = kept).
    rejsig : float
        Rejection threshold expressed in standard deviations below the mean.

    Returns
    -------
    new_mask : np.ndarray of bool
        Updated good mask (a monotone subset of ``good_mask``).
    n_newly_rejected : int
        Number of samples rejected in this round.
    """
    good_lls = sample_lls[good_mask]
    ll_mean = float(good_lls.mean())
    ll_std = float(good_lls.std())  # ddof=0 → sqrt(E[x^2]-E[x]^2), matches Fortran
    threshold = ll_mean - rejsig * ll_std
    new_mask = good_mask & (sample_lls >= threshold)
    n_newly_rejected = int(good_mask.sum() - new_mask.sum())
    return new_mask, n_newly_rejected


def _compute_single_sample_loglik(
    data_white: jnp.ndarray,
    c: jnp.ndarray,
    W: jnp.ndarray,
    alpha: jnp.ndarray,
    mu: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    log_det_sphere: float,
    chunk_size: int | None = None,
) -> jnp.ndarray:
    """Per-sample total log-likelihood for single-model rejection, optionally chunked.

    Mirrors :func:`jamica.multimodel.compute_model_sample_loglik` so long
    recordings do not allocate full ``(n_components, n_mix, n_samples)``
    intermediates during single-model rejection passes.
    """
    n_samples = data_white.shape[1]
    offset = compute_log_det_W(W) + log_det_sphere
    if chunk_size is None or chunk_size >= n_samples:
        y = jnp.dot(W, data_white - c[:, None])
        return compute_source_loglikelihood(y, alpha, mu, beta, rho) + offset
    blocks = [
        compute_source_loglikelihood(
            jnp.dot(W, data_white[:, start : start + chunk_size] - c[:, None]),
            alpha,
            mu,
            beta,
            rho,
        )
        + offset
        for start in range(0, n_samples, chunk_size)
    ]
    return jnp.concatenate(blocks, axis=0)


@partial(
    jax.jit,
    # Stage 3F: donate the previous-iteration state buffers (W,A,c,alpha,mu,beta,
    # rho — positions 0-6; NOT gm, which is returned unchanged) so XLA reuses them
    # in-place. Safe because the fit loop always accepts the returned (guarded)
    # state, so these inputs are never read again after the call.
    donate_argnums=(0, 1, 2, 3, 4, 5, 6),
    static_argnames=[
        "do_newton",
        "update_c",
        "do_sphere",
        "doscaling",
        "update_alpha",
        "update_mu",
        "update_beta",
        "update_rho",
        "sched_cfg",
    ],
)
def _amica_step(
    # State variables
    W: jnp.ndarray,
    A: jnp.ndarray,
    c: jnp.ndarray,
    alpha: jnp.ndarray,
    mu: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    gm: jnp.ndarray,
    # Static data
    data_white: jnp.ndarray,
    log_det_sphere: float,
    # Config scalars
    newt_start_iter: int,
    iteration: int,
    invsigmin: float,
    invsigmax: float,
    minrho: float,
    maxrho: float,
    # Config flags (static)
    do_newton: bool,
    update_c: bool,
    do_sphere: bool,
    doscaling: bool,
    update_alpha: bool,
    update_mu: bool,
    update_beta: bool,
    update_rho: bool,
    *,
    sched_state: ScheduleState,
    sched_cfg: ScheduleConfig,
):
    """Single JIT-compiled AMICA iteration step.

    Parameters
    ----------
    W : jnp.ndarray, shape (n_components, n_components)
        Current unmixing matrix.
    A : jnp.ndarray, shape (n_components, n_components)
        Current mixing matrix.
    c : jnp.ndarray, shape (n_components,)
        Current model centers.
    alpha : jnp.ndarray, shape (n_mix, n_components)
        Current mixture weights.
    mu : jnp.ndarray, shape (n_mix, n_components)
        Current mixture locations.
    beta : jnp.ndarray, shape (n_mix, n_components)
        Current mixture inverse scales.
    rho : jnp.ndarray, shape (n_mix, n_components)
        Current mixture shapes.
    gm : jnp.ndarray, shape (n_models,)
        Current model weights (unchanged for single-model).
    data_white : jnp.ndarray, shape (n_components, n_samples)
        Whitened input data.
    log_det_sphere : float
        Log determinant of the sphering matrix.
    newt_start_iter : int
        1-based iteration to start applying Newton corrections.
    iteration : int
        Current 0-based iteration index.
    invsigmin : float
        Minimum allowed inverse scale parameter.
    invsigmax : float
        Maximum allowed inverse scale parameter.
    minrho : float
        Minimum allowed shape parameter.
    maxrho : float
        Maximum allowed shape parameter.
    do_newton : bool
        Whether to apply Newton correction.
    update_c : bool
        Whether to center the data via model centers.
    do_sphere : bool
        Whether to use sphered data (affects log-likelihood).
    doscaling : bool
        Whether to re-scale mixing columns to unit norm.
    update_alpha : bool
        Whether to update mixture weights.
    update_mu : bool
        Whether to update mixture locations.
    update_beta : bool
        Whether to update mixture scales.
    update_rho : bool
        Whether to update mixture shapes.
    sched_state : ScheduleState
        Mutable per-iteration learning-rate and stopping schedule state.
    sched_cfg : ScheduleConfig
        Static schedule hyperparameters.

    Returns
    -------
    W_new, A_new, c_new, alpha_new, mu_new, beta_new, rho_new, gm_new : jnp.ndarray
        Updated (or guarded) model parameters.
    ll : float
        Average log-likelihood per component per sample of the pre-update state.
    is_good : bool
        Whether the step produced finite values.
    newton_used : bool
        Whether the Newton correction was actively applied.
    new_sched_state : ScheduleState
        Updated schedule state.
    should_stop : bool
        Whether a stopping criterion fired before the M-step.
    """

    # 1. E-step: Compute sources
    # y = W * (x - c)
    y = jnp.dot(W, data_white - c[:, None])
    n_samples = y.shape[1]
    n_components = W.shape[0]

    # 2. Compute scores
    g = compute_all_scores(y, alpha, mu, beta, rho)

    # 3. Compute Log-Likelihood
    ll = compute_total_loglikelihood(y, W, alpha, mu, beta, rho, log_det_sphere)

    # 4. Natural Gradient on A
    gy = jnp.dot(g, y.T) / n_samples
    dA_local = jnp.eye(n_components, dtype=W.dtype) - gy

    # 5. Newton Correction
    def apply_newton(operands):
        y_, alpha_, mu_, beta_, rho_ = operands
        sigma2, kappa, lambda_ = compute_newton_terms(y_, alpha_, mu_, beta_, rho_)
        lambda_pos = jnp.all(lambda_ > 0)
        Wtmp_newt, posdef_newt = apply_full_newton_correction(dA_local, sigma2, kappa, lambda_)
        is_valid = lambda_pos & posdef_newt
        return jnp.where(is_valid, Wtmp_newt, dA_local), is_valid

    if do_newton:
        Wtmp, newton_used = jax.lax.cond(
            newton_active(do_newton, iteration, newt_start_iter),
            apply_newton,
            lambda _: (dA_local, jnp.array(False)),
            (y, alpha, mu, beta, rho),
        )
    else:
        Wtmp = dA_local
        newton_used = jnp.array(False)

    # 6. Resolve learning rate and pre-M-step stopping via shared schedule
    dAk = A @ Wtmp
    grad_norm = compute_grad_norm(dAk)
    sched_cand, lrate_eff, rholrate_eff, should_stop = advance_schedule(
        sched_state, sched_cfg, ll, grad_norm, newton_used, iteration
    )

    # 7. Update A and W = inv(A)
    A_new, W_new, aw_ok = _update_A_W(A, W, dAk, lrate_eff)
    is_good = jnp.isfinite(ll) & aw_ok

    # 8. M-step: Update PDF parameters
    pconfig = ParamConfig(
        invsigmin,
        invsigmax,
        minrho,
        maxrho,
        update_alpha,
        update_mu,
        update_beta,
        update_rho,
        rholrate_eff,
    )
    alpha_new, mu_new, beta_new, rho_new = update_all_pdf_params(
        y, alpha, mu, beta, rho, pconfig, rholrate_eff
    )

    # 9. Update model center.
    c_new = jnp.mean(data_white, axis=1) if update_c else c

    # 10. Scaling
    if doscaling:
        A_new, W_new, mu_new, beta_new = _rescale_columns(A_new, W_new, mu_new, beta_new)

    # Guard state outputs against NaN/Inf or converged pre-M-step exit.
    do_apply = is_good & (~should_stop)
    W_new, A_new, c_new, alpha_new, mu_new, beta_new, rho_new = keep_old_unless(
        do_apply,
        (W_new, A_new, c_new, alpha_new, mu_new, beta_new, rho_new),
        (W, A, c, alpha, mu, beta, rho),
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
        gm,
        ll,
        is_good,
        newton_used,
        new_sched_state,
        should_stop,
    )


def _m_step_from_stats_single(
    totals,
    data_sum_total,
    n_total,
    W,
    A,
    c,
    alpha,
    mu,
    beta,
    rho,
    gm,
    newt_start_iter,
    iteration,
    invsigmin,
    invsigmax,
    minrho,
    maxrho,
    do_newton,
    update_c,
    doscaling,
    update_alpha,
    update_mu,
    update_beta,
    update_rho,
    *,
    sched_state: ScheduleState,
    sched_cfg: ScheduleConfig,
):
    """Shared single-model M-step from accumulated E-step sufficient statistics.

    Used by both ``_amica_step_chunked`` and ``_amica_step_fused`` so the two
    paths share one Newton, schedule, A/W update, scaling, and guard path.
    """
    from .updates import (
        apply_alpha_update_from_stats,
        apply_beta_update_from_stats,
        apply_full_newton_correction,
        apply_mu_update_from_stats,
        apply_rho_update_from_stats,
        compute_newton_terms_from_stats,
    )

    n_components = W.shape[0]
    dtype = W.dtype
    ll = totals.ll_sum / n_total / n_components

    gy = (totals.gy_partial / n_total).astype(dtype)
    dA_local = jnp.eye(n_components, dtype=dtype) - gy

    def _apply_newton_stats(_):
        sigma2, kappa, lambda_ = compute_newton_terms_from_stats(
            totals.sigma2_partial,
            totals.resp_sum,
            totals.kappa_numer,
            totals.lambda_numer,
            mu,
            beta,
            n_total,
        )
        lambda_pos = jnp.all(lambda_ > 0)
        Wtmp_newt, posdef_newt = apply_full_newton_correction(dA_local, sigma2, kappa, lambda_)
        is_valid = lambda_pos & posdef_newt
        return jnp.where(is_valid, Wtmp_newt, dA_local).astype(dtype), is_valid

    def _skip_newton(_):
        return dA_local, jnp.array(False)

    if do_newton:
        Wtmp, newton_used = jax.lax.cond(
            newton_active(do_newton, iteration, newt_start_iter),
            _apply_newton_stats,
            _skip_newton,
            None,
        )
    else:
        Wtmp = dA_local
        newton_used = jnp.array(False)

    dAk = A @ Wtmp
    grad_norm = compute_grad_norm(dAk)
    sched_cand, lrate_eff, rholrate_eff, should_stop = advance_schedule(
        sched_state, sched_cfg, ll, grad_norm, newton_used, iteration
    )

    A_new, W_new, aw_ok = _update_A_W(A, W, dAk, lrate_eff)
    is_good = jnp.isfinite(ll) & aw_ok

    alpha_new = apply_alpha_update_from_stats(totals.resp_sum, n_total) if update_alpha else alpha
    mu_new = (
        apply_mu_update_from_stats(mu, totals.mu_numer, totals.mu_denom_le2) if update_mu else mu
    )
    beta_new = (
        apply_beta_update_from_stats(
            beta,
            totals.resp_sum,
            totals.beta_denom_le2,
            invsigmin,
            invsigmax,
        )
        if update_beta
        else beta
    )
    rho_new = (
        apply_rho_update_from_stats(
            rho, totals.rho_numer, totals.resp_sum, rholrate_eff, minrho, maxrho
        )
        if update_rho
        else rho
    )
    c_new = data_sum_total / n_total if update_c else c

    if doscaling:
        A_new, W_new, mu_new, beta_new = _rescale_columns(A_new, W_new, mu_new, beta_new)

    do_apply = is_good & (~should_stop)
    W_new, A_new, c_new, alpha_new, mu_new, beta_new, rho_new = keep_old_unless(
        do_apply,
        (W_new, A_new, c_new, alpha_new, mu_new, beta_new, rho_new),
        (W, A, c, alpha, mu, beta, rho),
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
        gm,
        ll,
        is_good,
        newton_used,
        new_sched_state,
        should_stop,
    )


def _amica_step_chunked(
    W,
    A,
    c,
    alpha,
    mu,
    beta,
    rho,
    gm,
    data_white,
    log_det_sphere,
    newt_start_iter,
    iteration,
    invsigmin,
    invsigmax,
    minrho,
    maxrho,
    do_newton,
    update_c,
    do_sphere,
    doscaling,
    update_alpha,
    update_mu,
    update_beta,
    update_rho,
    *,
    chunk_size: int,
    sample_weight=None,
    sched_state: ScheduleState,
    sched_cfg: ScheduleConfig,
):
    """Chunked-accumulator version of _amica_step for CPU memory scalability.

    Loops over the time axis in chunks of ``chunk_size``, accumulates
    sufficient statistics only, then delegates to :func:`_m_step_from_stats_single`.
    Mathematically equivalent to ``_amica_step`` up to float64 rounding
    (O(eps*T) ~ 1e-10). Not JIT-compiled at the outer level (Python for-loop),
    but the per-chunk ``compute_chunk_stats`` IS JIT-compiled.

    Parameters
    ----------
    W : jnp.ndarray, shape (n_components, n_components)
        Current unmixing matrix.
    A : jnp.ndarray, shape (n_components, n_components)
        Current mixing matrix.
    c : jnp.ndarray, shape (n_components,)
        Current model centers.
    alpha : jnp.ndarray, shape (n_mix, n_components)
        Current mixture weights.
    mu : jnp.ndarray, shape (n_mix, n_components)
        Current mixture locations.
    beta : jnp.ndarray, shape (n_mix, n_components)
        Current mixture inverse scales.
    rho : jnp.ndarray, shape (n_mix, n_components)
        Current mixture shapes.
    gm : jnp.ndarray, shape (n_models,)
        Current model weights (unchanged for single-model).
    data_white : jnp.ndarray, shape (n_components, n_samples)
        Whitened input data.
    log_det_sphere : float
        Log determinant of the sphering matrix.
    newt_start_iter : int
        1-based iteration to start applying Newton corrections.
    iteration : int
        Current 0-based iteration index.
    invsigmin : float
        Minimum allowed inverse scale parameter.
    invsigmax : float
        Maximum allowed inverse scale parameter.
    minrho : float
        Minimum allowed shape parameter.
    maxrho : float
        Maximum allowed shape parameter.
    do_newton : bool
        Whether to apply Newton correction.
    update_c : bool
        Whether to center the data via model centers.
    do_sphere : bool
        Whether to use sphered data (affects log-likelihood).
    doscaling : bool
        Whether to re-scale mixing columns to unit norm.
    update_alpha : bool
        Whether to update mixture weights.
    update_mu : bool
        Whether to update mixture locations.
    update_beta : bool
        Whether to update mixture scales.
    update_rho : bool
        Whether to update mixture shapes.
    chunk_size : int
        Number of samples to process in each chunk.
    sample_weight : jnp.ndarray or None
        Optional per-sample 0/1 mask for likelihood-based sample rejection.
    sched_state : ScheduleState
        Mutable per-iteration learning-rate and stopping schedule state.
    sched_cfg : ScheduleConfig
        Static schedule hyperparameters.

    Returns
    -------
    W_new, A_new, c_new, alpha_new, mu_new, beta_new, rho_new, gm_new : jnp.ndarray
        Updated (or guarded) model parameters.
    ll : float
        Average log-likelihood per component per sample of the pre-update state.
    is_good : bool
        Whether the step produced finite values.
    newton_used : bool
        Whether the Newton correction was actively applied.
    new_sched_state : ScheduleState
        Updated schedule state.
    should_stop : bool
        Whether a stopping criterion fired before the M-step.
    """
    from .accumulators import add_stats, compute_chunk_stats, zero_stats

    n_samples = data_white.shape[1]
    n_components = W.shape[0]
    n_mix = alpha.shape[0]
    dtype = W.dtype

    totals = zero_stats(n_components, n_mix, dtype=dtype)
    data_sum_total = jnp.zeros((n_components,), dtype=dtype)

    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        data_chunk = data_white[:, start:stop] - c[:, None]
        w_chunk = None if sample_weight is None else sample_weight[start:stop]
        stats = compute_chunk_stats(
            data_chunk,
            W,
            alpha,
            mu,
            beta,
            rho,
            log_det_sphere,
            w_chunk,
            estep="fused",
        )
        totals = add_stats(totals, stats)
        if sample_weight is None:
            data_sum_total = data_sum_total + jnp.sum(data_white[:, start:stop], axis=1)
        else:
            data_sum_total = data_sum_total + jnp.sum(w_chunk * data_white[:, start:stop], axis=1)

    n_total = float(n_samples) if sample_weight is None else jnp.sum(sample_weight)
    return _m_step_from_stats_single(
        totals,
        data_sum_total,
        n_total,
        W,
        A,
        c,
        alpha,
        mu,
        beta,
        rho,
        gm,
        newt_start_iter,
        iteration,
        invsigmin,
        invsigmax,
        minrho,
        maxrho,
        do_newton,
        update_c,
        doscaling,
        update_alpha,
        update_mu,
        update_beta,
        update_rho,
        sched_state=sched_state,
        sched_cfg=sched_cfg,
    )


_SCAN_BLOCK_STEPS = 10


def _steps_until_scan_boundary(
    iteration: int,
    max_iter: int,
    *,
    do_newton: bool,
    newt_start: int,
    do_reject: bool,
    rejstart: int,
    rejint: int,
    rej_count: int,
    numrej: int,
    has_checkpoint: bool,
    writestep: int,
) -> int:
    """Return consecutive iterations from ``iteration`` before the next phase boundary.

    A batched ``jax.lax.scan`` block may run across ``k`` iterations only when
    none of them crosses ``max_iter``, enters the Newton phase mid-block,
    triggers likelihood-based sample rejection, or lands on a checkpoint write
    boundary.
    """
    rem = max_iter - iteration
    step = iteration + 1

    if do_newton and step < newt_start:
        rem = min(rem, newt_start - step)

    if do_reject and numrej > 0 and rej_count < numrej and rejint > 0:
        if step <= rejstart:
            rem = min(rem, rejstart - step)
        else:
            offset = (step - rejstart) % rejint
            rem = min(rem, 0 if offset == 0 else rejint - offset)

    if has_checkpoint and writestep > 0:
        rem = min(rem, (writestep - (step % writestep)) % writestep)

    return rem


def _scan_em_steps(
    step_body: Callable[..., Any],
    state: tuple[jnp.ndarray, ...],
    sched_state: ScheduleState,
    start_iter: jnp.ndarray,
    n_steps: jnp.ndarray,
    block_steps: int,
):
    """Run up to ``n_steps <= block_steps`` EM iterations in ``jax.lax.scan``."""
    ll_hist_dtype = jnp.float64 if (HAS_JAX and jax.config.x64_enabled) else jnp.float32
    zero_ll = jnp.asarray(0.0, dtype=ll_hist_dtype)
    true_b = jnp.asarray(True, dtype=jnp.bool_)
    false_b = jnp.asarray(False, dtype=jnp.bool_)

    def _body(carry, offset):
        W, A, c, alpha, mu, beta, rho, gm, sched, stopped = carry
        it = start_iter + offset

        def _do_step(_):
            (
                W_n,
                A_n,
                c_n,
                alpha_n,
                mu_n,
                beta_n,
                rho_n,
                gm_n,
                ll,
                is_good,
                newton_used,
                new_sched,
                should_stop,
            ) = step_body(W, A, c, alpha, mu, beta, rho, gm, it, sched)
            is_good_b = jnp.asarray(is_good, dtype=jnp.bool_)
            newton_b = jnp.asarray(newton_used, dtype=jnp.bool_)
            stop_b = jnp.asarray(should_stop, dtype=jnp.bool_)
            next_stopped = is_good_b & stop_b
            return (
                (W_n, A_n, c_n, alpha_n, mu_n, beta_n, rho_n, gm_n, new_sched, next_stopped),
                (
                    jnp.asarray(ll, dtype=ll_hist_dtype),
                    is_good_b,
                    newton_b,
                    stop_b,
                    true_b,
                    new_sched.lrate,
                ),
            )

        def _do_noop(_):
            return (
                carry,
                (zero_ll, true_b, false_b, false_b, false_b, sched.lrate),
            )

        skip = stopped | (offset >= n_steps)
        return jax.lax.cond(skip, _do_noop, _do_step, None)

    init_carry = (*state, sched_state, false_b)
    offsets = jnp.arange(block_steps, dtype=jnp.int32)
    final_carry, history = jax.lax.scan(_body, init_carry, offsets)
    W_f, A_f, c_f, alpha_f, mu_f, beta_f, rho_f, gm_f, sched_f, _stopped_f = final_carry
    return W_f, A_f, c_f, alpha_f, mu_f, beta_f, rho_f, gm_f, sched_f, history


def _amica_step_fused_body(
    W,
    A,
    c,
    alpha,
    mu,
    beta,
    rho,
    gm,
    data_white,
    log_det_sphere,
    newt_start_iter,
    iteration,
    invsigmin,
    invsigmax,
    minrho,
    maxrho,
    do_newton,
    update_c,
    do_sphere,
    doscaling,
    update_alpha,
    update_mu,
    update_beta,
    update_rho,
    *,
    sample_weight=None,
    block_size=None,
    rho_mode: str = "general",
    compute_newton: bool = True,
    estep_dtype=None,
    estep: str = "auto",
    data_sum_unweighted=None,
    sched_state: ScheduleState,
    sched_cfg: ScheduleConfig,
    parallel_blocks: int = 1,
    shard_mesh=None,
    data_rem=None,
    sample_weight_rem=None,
    n_samples_total: int | None = None,
):
    """Un-jitted fused single-model EM step shared by single-step and scanned runs."""
    from .accumulators import _weighted_data_sum, accumulate_stats, accumulate_stats_sharded

    n_samples = data_white.shape[1] if n_samples_total is None else n_samples_total
    if shard_mesh is not None:
        totals = accumulate_stats_sharded(
            data_white,
            data_rem,
            c,
            W,
            alpha,
            mu,
            beta,
            rho,
            log_det_sphere,
            sample_weight,
            sample_weight_rem,
            block_size,
            mesh=shard_mesh,
            rho_mode=rho_mode,
            compute_rho=update_rho,
            compute_newton=compute_newton,
            compute_data_sum=False,
            estep_dtype=estep_dtype,
            estep=estep,
        )
    else:
        totals = accumulate_stats(
            data_white,
            c,
            W,
            alpha,
            mu,
            beta,
            rho,
            log_det_sphere,
            sample_weight,
            block_size,
            rho_mode=rho_mode,
            compute_rho=update_rho,
            compute_newton=compute_newton,
            compute_data_sum=False,
            estep_dtype=estep_dtype,
            estep=estep,
            parallel_blocks=parallel_blocks,
        )
    if sample_weight is None:
        n_total = float(n_samples)
        data_sum_total = (
            jnp.sum(data_white, axis=1).astype(W.dtype)
            if data_sum_unweighted is None
            else data_sum_unweighted
        )
    else:
        is_mixed = estep_dtype is not None and jnp.dtype(estep_dtype) != W.dtype
        if is_mixed:
            n_total = totals.n_chunk
            data_sum_total = _weighted_data_sum(data_white, sample_weight, block_size, W.dtype)
        else:
            n_total = jnp.sum(sample_weight)
            data_sum_total = jnp.sum(sample_weight * data_white, axis=1)

    return _m_step_from_stats_single(
        totals,
        data_sum_total,
        n_total,
        W,
        A,
        c,
        alpha,
        mu,
        beta,
        rho,
        gm,
        newt_start_iter,
        iteration,
        invsigmin,
        invsigmax,
        minrho,
        maxrho,
        do_newton,
        update_c,
        doscaling,
        update_alpha,
        update_mu,
        update_beta,
        update_rho,
        sched_state=sched_state,
        sched_cfg=sched_cfg,
    )


@partial(
    jax.jit,
    # Stage 3F: donate previous-iteration state buffers (W,A,c,alpha,mu,beta,rho —
    # positions 0-6; NOT gm) for in-place reuse. Safe: the fit loop always accepts
    # the returned (guarded) state, so these inputs are never reused post-call.
    donate_argnums=(0, 1, 2, 3, 4, 5, 6),
    static_argnames=[
        "do_newton",
        "update_c",
        "do_sphere",
        "doscaling",
        "update_alpha",
        "update_mu",
        "update_beta",
        "update_rho",
        "block_size",
        "rho_mode",
        "compute_newton",
        "estep_dtype",
        "estep",
        "sched_cfg",
        "parallel_blocks",
        "shard_mesh",
        "n_samples_total",
    ],
)
def _amica_step_fused(
    W,
    A,
    c,
    alpha,
    mu,
    beta,
    rho,
    gm,
    data_white,
    log_det_sphere,
    newt_start_iter,
    iteration,
    invsigmin,
    invsigmax,
    minrho,
    maxrho,
    do_newton,
    update_c,
    do_sphere,
    doscaling,
    update_alpha,
    update_mu,
    update_beta,
    update_rho,
    *,
    sample_weight=None,
    block_size=None,
    rho_mode: str = "general",
    compute_newton: bool = True,
    estep_dtype=None,
    estep: str = "auto",
    data_sum_unweighted=None,
    sched_state: ScheduleState,
    sched_cfg: ScheduleConfig,
    parallel_blocks: int = 1,
    shard_mesh=None,
    data_rem=None,
    sample_weight_rem=None,
    n_samples_total: int | None = None,
):
    """Single-graph fused step (Stage 3D).

    Same contract as ``_amica_step`` but computes responsibilities ONCE via the
    fused accumulator (``accumulate_stats``) and derives the score,
    log-likelihood, Newton terms, and M-step sufficient statistics from that
    single pass — all inside ONE ``@jax.jit`` graph.

    ``_amica_step`` recomputes the generalized-Gaussian log-pdf 3-4x per
    iteration (``compute_all_scores`` + ``compute_total_loglikelihood`` +
    ``compute_newton_terms`` + ``update_all_pdf_params``). This version does it
    once. Numerically equivalent up to float64 rounding — the chunked path it
    reuses is parity-tested against ``_amica_step`` (``rel_err < 1e-4``).

    Unlike the eager ``_amica_step_chunked`` (Python loop + per-call dispatch),
    this is one fused XLA program, so it keeps the GPU launch profile of
    ``_amica_step`` while dropping the recompute.

    ``block_size`` bounds the E-step's ``(n_comp, n_mix, block)`` temporaries,
    which otherwise scale with the recording and set the peak. It blocks *inside*
    this graph, so unlike ``_amica_step_chunked`` it costs no extra dispatches.
    ``block_size=None`` keeps the full-batch graph.
    """
    return _amica_step_fused_body(
        W,
        A,
        c,
        alpha,
        mu,
        beta,
        rho,
        gm,
        data_white,
        log_det_sphere,
        newt_start_iter,
        iteration,
        invsigmin,
        invsigmax,
        minrho,
        maxrho,
        do_newton,
        update_c,
        do_sphere,
        doscaling,
        update_alpha,
        update_mu,
        update_beta,
        update_rho,
        sample_weight=sample_weight,
        block_size=block_size,
        rho_mode=rho_mode,
        compute_newton=compute_newton,
        estep_dtype=estep_dtype,
        estep=estep,
        data_sum_unweighted=data_sum_unweighted,
        sched_state=sched_state,
        sched_cfg=sched_cfg,
        parallel_blocks=parallel_blocks,
        shard_mesh=shard_mesh,
        data_rem=data_rem,
        sample_weight_rem=sample_weight_rem,
        n_samples_total=n_samples_total,
    )


@partial(
    jax.jit,
    donate_argnums=(0, 1, 2, 3, 4, 5, 6),
    static_argnames=[
        "do_newton",
        "update_c",
        "do_sphere",
        "doscaling",
        "update_alpha",
        "update_mu",
        "update_beta",
        "update_rho",
        "block_size",
        "rho_mode",
        "compute_newton",
        "estep_dtype",
        "estep",
        "sched_cfg",
        "block_steps",
        "parallel_blocks",
        "shard_mesh",
        "n_samples_total",
    ],
)
def _amica_scan_fused(
    W,
    A,
    c,
    alpha,
    mu,
    beta,
    rho,
    gm,
    data_white,
    log_det_sphere,
    newt_start_iter,
    start_iter,
    invsigmin,
    invsigmax,
    minrho,
    maxrho,
    do_newton,
    update_c,
    do_sphere,
    doscaling,
    update_alpha,
    update_mu,
    update_beta,
    update_rho,
    *,
    sample_weight=None,
    block_size=None,
    rho_mode: str = "general",
    compute_newton: bool = True,
    estep_dtype=None,
    estep: str = "auto",
    data_sum_unweighted=None,
    sched_state: ScheduleState,
    sched_cfg: ScheduleConfig,
    n_steps: jnp.ndarray | None = None,
    block_steps: int = _SCAN_BLOCK_STEPS,
    parallel_blocks: int = 1,
    shard_mesh=None,
    data_rem=None,
    sample_weight_rem=None,
    n_samples_total: int | None = None,
):
    """Batched single-model fused EM block executed via ``jax.lax.scan``."""

    def _step(W_s, A_s, c_s, alpha_s, mu_s, beta_s, rho_s, gm_s, it_s, sched_s):
        return _amica_step_fused_body(
            W_s,
            A_s,
            c_s,
            alpha_s,
            mu_s,
            beta_s,
            rho_s,
            gm_s,
            data_white,
            log_det_sphere,
            newt_start_iter,
            it_s,
            invsigmin,
            invsigmax,
            minrho,
            maxrho,
            do_newton,
            update_c,
            do_sphere,
            doscaling,
            update_alpha,
            update_mu,
            update_beta,
            update_rho,
            sample_weight=sample_weight,
            block_size=block_size,
            rho_mode=rho_mode,
            compute_newton=compute_newton,
            estep_dtype=estep_dtype,
            estep=estep,
            data_sum_unweighted=data_sum_unweighted,
            sched_state=sched_s,
            sched_cfg=sched_cfg,
            parallel_blocks=parallel_blocks,
            shard_mesh=shard_mesh,
            data_rem=data_rem,
            sample_weight_rem=sample_weight_rem,
            n_samples_total=n_samples_total,
        )

    eff_steps = jnp.asarray(block_steps if n_steps is None else n_steps, dtype=jnp.int32)
    return _scan_em_steps(
        _step,
        (W, A, c, alpha, mu, beta, rho, gm),
        sched_state,
        start_iter,
        eff_steps,
        block_steps,
    )


def _amica_step_multimodel_body(
    W,
    A,
    c,
    alpha,
    mu,
    beta,
    rho,
    gm,
    data_white,
    log_det_sphere,
    newt_start_iter,
    iteration,
    invsigmin,
    invsigmax,
    minrho,
    maxrho,
    do_newton,
    update_c,
    do_sphere,
    doscaling,
    update_alpha,
    update_mu,
    update_beta,
    update_rho,
    *,
    sample_weight=None,
    block_size=None,
    rho_mode: str = "general",
    compute_newton: bool = True,
    estep_dtype=None,
    estep: str = "auto",
    sched_state: ScheduleState,
    sched_cfg: ScheduleConfig,
):
    """Un-jitted multi-model EM step shared by single-step and scanned runs."""
    from .multimodel import accumulate_stats_mm, m_step_mm

    totals = accumulate_stats_mm(
        data_white,
        W,
        c,
        alpha,
        mu,
        beta,
        rho,
        gm,
        log_det_sphere,
        sample_weight,
        block_size,
        rho_mode=rho_mode,
        compute_rho=update_rho,
        compute_newton=compute_newton,
        estep_dtype=estep_dtype,
        estep=estep,
    )
    # n_chunk now carries the effective good-sample count: == n_samples with no
    # rejection, == sum(sample_weight) when rejecting (so gm/ll normalize correctly).
    n_total = totals.n_chunk
    return m_step_mm(
        totals,
        W,
        A,
        c,
        alpha,
        mu,
        beta,
        rho,
        gm,
        n_total,
        iteration,
        newt_start_iter,
        invsigmin,
        invsigmax,
        minrho,
        maxrho,
        do_newton,
        update_c,
        doscaling,
        sched_state=sched_state,
        sched_cfg=sched_cfg,
        update_alpha=update_alpha,
        update_mu=update_mu,
        update_beta=update_beta,
        update_rho=update_rho,
    )


@partial(
    jax.jit,
    static_argnames=[
        "do_newton",
        "update_c",
        "do_sphere",
        "doscaling",
        "update_alpha",
        "update_mu",
        "update_beta",
        "update_rho",
        "block_size",
        "rho_mode",
        "compute_newton",
        "estep_dtype",
        "estep",
        "sched_cfg",
    ],
)
def _amica_step_multimodel(
    W,
    A,
    c,
    alpha,
    mu,
    beta,
    rho,
    gm,
    data_white,
    log_det_sphere,
    newt_start_iter,
    iteration,
    invsigmin,
    invsigmax,
    minrho,
    maxrho,
    do_newton,
    update_c,
    do_sphere,
    doscaling,
    update_alpha,
    update_mu,
    update_beta,
    update_rho,
    *,
    sample_weight=None,
    block_size=None,
    rho_mode: str = "general",
    compute_newton: bool = True,
    estep_dtype=None,
    estep: str = "auto",
    sched_state: ScheduleState,
    sched_cfg: ScheduleConfig,
):
    """Single-graph multi-model step (num_models > 1) with optional in-graph blocking."""
    return _amica_step_multimodel_body(
        W,
        A,
        c,
        alpha,
        mu,
        beta,
        rho,
        gm,
        data_white,
        log_det_sphere,
        newt_start_iter,
        iteration,
        invsigmin,
        invsigmax,
        minrho,
        maxrho,
        do_newton,
        update_c,
        do_sphere,
        doscaling,
        update_alpha,
        update_mu,
        update_beta,
        update_rho,
        sample_weight=sample_weight,
        block_size=block_size,
        rho_mode=rho_mode,
        compute_newton=compute_newton,
        estep_dtype=estep_dtype,
        estep=estep,
        sched_state=sched_state,
        sched_cfg=sched_cfg,
    )


@partial(
    jax.jit,
    donate_argnums=(0, 1, 2, 3, 4, 5, 6, 7),
    static_argnames=[
        "do_newton",
        "update_c",
        "do_sphere",
        "doscaling",
        "update_alpha",
        "update_mu",
        "update_beta",
        "update_rho",
        "block_size",
        "rho_mode",
        "compute_newton",
        "estep_dtype",
        "estep",
        "sched_cfg",
        "block_steps",
    ],
)
def _amica_scan_multimodel(
    W,
    A,
    c,
    alpha,
    mu,
    beta,
    rho,
    gm,
    data_white,
    log_det_sphere,
    newt_start_iter,
    start_iter,
    invsigmin,
    invsigmax,
    minrho,
    maxrho,
    do_newton,
    update_c,
    do_sphere,
    doscaling,
    update_alpha,
    update_mu,
    update_beta,
    update_rho,
    *,
    sample_weight=None,
    block_size=None,
    rho_mode: str = "general",
    compute_newton: bool = True,
    estep_dtype=None,
    estep: str = "auto",
    sched_state: ScheduleState,
    sched_cfg: ScheduleConfig,
    n_steps: jnp.ndarray | None = None,
    block_steps: int = _SCAN_BLOCK_STEPS,
):
    """Batched multi-model EM block executed via ``jax.lax.scan``."""

    def _step(W_s, A_s, c_s, alpha_s, mu_s, beta_s, rho_s, gm_s, it_s, sched_s):
        return _amica_step_multimodel_body(
            W_s,
            A_s,
            c_s,
            alpha_s,
            mu_s,
            beta_s,
            rho_s,
            gm_s,
            data_white,
            log_det_sphere,
            newt_start_iter,
            it_s,
            invsigmin,
            invsigmax,
            minrho,
            maxrho,
            do_newton,
            update_c,
            do_sphere,
            doscaling,
            update_alpha,
            update_mu,
            update_beta,
            update_rho,
            sample_weight=sample_weight,
            block_size=block_size,
            rho_mode=rho_mode,
            compute_newton=compute_newton,
            estep_dtype=estep_dtype,
            estep=estep,
            sched_state=sched_s,
            sched_cfg=sched_cfg,
        )

    eff_steps = jnp.asarray(block_steps if n_steps is None else n_steps, dtype=jnp.int32)
    return _scan_em_steps(
        _step,
        (W, A, c, alpha, mu, beta, rho, gm),
        sched_state,
        start_iter,
        eff_steps,
        block_steps,
    )


def _amica_step_multimodel_chunked(
    W,
    A,
    c,
    alpha,
    mu,
    beta,
    rho,
    gm,
    data_white,
    log_det_sphere,
    newt_start_iter,
    iteration,
    invsigmin,
    invsigmax,
    minrho,
    maxrho,
    do_newton,
    update_c,
    do_sphere,
    doscaling,
    update_alpha,
    update_mu,
    update_beta,
    update_rho,
    *,
    chunk_size,
    sample_weight=None,
    sched_state: ScheduleState,
    sched_cfg: ScheduleConfig,
):
    """Chunked multi-model step: Python time-loop + one M-step on the totals."""
    from .multimodel import (
        add_stats_mm,
        compute_chunk_stats_mm,
        m_step_mm,
        zero_stats_mm,
    )

    n_models = W.shape[0]
    n_comp = W.shape[1]
    n_mix = alpha.shape[1]
    n_samples = data_white.shape[1]

    totals = zero_stats_mm(n_models, n_comp, n_mix, dtype=W.dtype)
    start = 0
    while start < n_samples:
        end = min(start + chunk_size, n_samples)
        w_chunk = None if sample_weight is None else sample_weight[start:end]
        totals = add_stats_mm(
            totals,
            compute_chunk_stats_mm(
                data_white[:, start:end],
                W,
                c,
                alpha,
                mu,
                beta,
                rho,
                gm,
                log_det_sphere,
                w_chunk,
                estep="fused",
            ),
        )
        start = end

    # n_chunk now carries the effective good-sample count: == n_samples with no
    # rejection, == sum(sample_weight) when rejecting (so gm/ll normalize correctly).
    n_total = totals.n_chunk
    return m_step_mm(
        totals,
        W,
        A,
        c,
        alpha,
        mu,
        beta,
        rho,
        gm,
        n_total,
        iteration,
        newt_start_iter,
        invsigmin,
        invsigmax,
        minrho,
        maxrho,
        do_newton,
        update_c,
        doscaling,
        sched_state=sched_state,
        sched_cfg=sched_cfg,
        update_alpha=update_alpha,
        update_mu=update_mu,
        update_beta=update_beta,
        update_rho=update_rho,
    )


@dataclass
class AmicaResult:
    """Container for AMICA results.

    Notes
    -----
    **Matrix naming convention**

    AMICA operates in whitened space. Matrices are stored in both spaces
    with explicit suffixes to avoid ambiguity:

    - ``*_white_`` — whitened space (after sphering)
    - ``*_sensor_`` — original sensor space

    The relationship is::

        x_white = whitener_ @ (data * data_scale - mean_)
        sources = unmixing_matrix_white_ @ (x_white - c_)
        data = (mixing_matrix_sensor_ @ sources + dewhitener_ @ c_ + mean_) / data_scale

    Attributes
    ----------
    unmixing_matrix_white_ : np.ndarray
        Unmixing matrix W in whitened space: ``sources = W @ (x_white - c)``.
        Shape ``(n_components, n_components)`` or ``(n_models, n_components, n_components)``.
    mixing_matrix_white_ : np.ndarray
        Mixing matrix A in whitened space: ``x_white = A @ sources + c``.
        Shape ``(n_components, n_components)`` or ``(n_models, n_components, n_components)``.
    unmixing_matrix_sensor_ : np.ndarray
        Full unmixing in sensor space: ``W @ sphere``.
        Shape ``(n_components, n_channels)`` or ``(n_models, n_components, n_channels)``.
    mixing_matrix_sensor_ : np.ndarray
        Full mixing in sensor space: ``desphere @ A``.
        Shape ``(n_channels, n_components)`` or ``(n_models, n_channels, n_components)``.
    whitener_ : np.ndarray, shape (n_components, n_channels)
        Sphering/whitening matrix S.
    dewhitener_ : np.ndarray, shape (n_channels, n_components)
        Dewhitening matrix (pseudo-inverse of sphere).
    mean_ : np.ndarray, shape (n_channels,)
        Data mean removed during preprocessing (in scaled units).
    alpha_ : np.ndarray, shape (n_mix, n_components) or (n_models, n_mix, n_components)
        Mixture weights for each component.
    mu_ : np.ndarray, shape (n_mix, n_components) or (n_models, n_mix, n_components)
        Location parameters.
    rho_ : np.ndarray, shape (n_mix, n_components) or (n_models, n_mix, n_components)
        Shape parameters.
    sbeta_ : np.ndarray, shape (n_mix, n_components) or (n_models, n_mix, n_components)
        Inverse scale parameters (``beta = 1 / sigma``).
    c_ : np.ndarray, shape (n_components,) or (n_models, n_components)
        Model centers in whitened space.
    gm_ : np.ndarray, shape (n_models,)
        Model weights (for multi-model).
    log_likelihood : np.ndarray, shape (n_accepted_iterations,)
        Log-likelihood for each numerically valid, accepted iteration.
    iteration_times : np.ndarray, shape (n_iter,)
        Wall-clock time per iteration in seconds. When JAX fused iterations
        are batched inside ``jax.lax.scan``, iterations within a multi-step
        block record the block's average time per executed iteration (while
        iteration 0, phase-transition iterations, and rejection/checkpoint
        boundary iterations remain single-iteration measurements).
    elapsed_times : np.ndarray, shape (n_iter,)
        Cumulative wall-clock time in seconds (linearly interpolated across
        iterations within each ``jax.lax.scan`` block).
    n_iter : int
        Number of solver iterations attempted. This can exceed
        ``len(log_likelihood)`` when a guarded update encounters NaN or Inf.
    converged : bool
        Whether the algorithm converged.
    data_scale : float
        Scalar multiplier applied to input data prior to preprocessing.
    model_posteriors_ : np.ndarray or None, shape (n_models, n_samples)
        Per-sample model posterior probabilities ``p(h | t)`` for multi-model
        fits; ``None`` for single-model fits.
    sample_mask_ : np.ndarray of bool or None, shape (n_samples,)
        Likelihood-based sample-rejection mask over the fit-input samples
        (True = kept). ``None`` when ``do_reject`` was off or never fired.
        Indexes the data passed to ``fit`` (post-decim / post-epoch-reject),
        not the original recording times.
    n_rejected_ : int
        Number of samples rejected (``(~sample_mask_).sum()``); 0 if no rejection.
    """

    unmixing_matrix_white_: np.ndarray
    mixing_matrix_white_: np.ndarray
    unmixing_matrix_sensor_: np.ndarray
    mixing_matrix_sensor_: np.ndarray
    whitener_: np.ndarray
    dewhitener_: np.ndarray
    mean_: np.ndarray
    alpha_: np.ndarray
    mu_: np.ndarray
    rho_: np.ndarray
    sbeta_: np.ndarray
    c_: np.ndarray
    gm_: np.ndarray
    log_likelihood: np.ndarray
    n_iter: int
    iteration_times: np.ndarray = field(default_factory=lambda: np.array([]))
    elapsed_times: np.ndarray = field(default_factory=lambda: np.array([]))
    converged: bool = False
    data_scale: float = 1.0
    # Multi-model only (num_models > 1): the model-posterior time-course
    # p(h|t), shape (n_models, n_samples). None for single-model fits.
    model_posteriors_: np.ndarray | None = None
    # Likelihood-based sample rejection (single-model do_reject). Boolean mask
    # over the fit-input samples, True = kept; None when rejection was not run.
    sample_mask_: np.ndarray | None = None
    n_rejected_: int = 0

    def to_mne(self, info, model_idx: int = 0):
        """Convert results to an MNE ``ICA`` object.

        AMICA decomposes sensor data ``x`` for model ``h`` as::

            sources = W_h @ (S @ (data_scale * x - mean) - c_h)
                    = (W_h @ S) @ (data_scale * x - (mean + dewhitener @ c_h))

        MNE's ``ICA._transform`` computes::

            sources = unmixing_matrix_ @ pca_components_[:n_comp] @ (x / pre_whitener_ - pca_mean_)

        We set ``pre_whitener_ = 1 / data_scale``, fold ``dewhitener @ c_h``
        into ``pca_mean_``, and use reduced QR on ``(W_h @ S).T = Q @ R`` so
        ``pca_components_[:n_comp] = Q.T`` (orthonormal rows) and
        ``unmixing_matrix_ = R.T`` satisfy ``R.T @ Q.T == W_h @ S`` exactly.

        Parameters
        ----------
        info : mne.Info
            Measurement info (from the Raw/Epochs used for fitting).
        model_idx : int
            Model index to export when ``self`` is a multi-model fit. Must be
            ``0`` for single-model results. Default is ``0``.

        Returns
        -------
        ica : mne.preprocessing.ICA
            Fitted MNE ICA object compatible with ``plot_components()``,
            ``get_sources()``, ``apply()``, and ICLabel.
        """
        from ._mne_common import build_mne_ica

        W_all = np.asarray(self.unmixing_matrix_white_, dtype=np.float64)
        c_all = np.asarray(self.c_, dtype=np.float64)
        if W_all.ndim == 3:
            n_models = W_all.shape[0]
            if not -n_models <= model_idx < n_models:
                raise IndexError(f"model_idx={model_idx} out of range for {n_models} models")
            model_idx = int(model_idx % n_models)
            W = W_all[model_idx]
            c_h = c_all[model_idx]
        else:
            if model_idx != 0:
                raise IndexError(f"model_idx={model_idx} out of range for single-model result")
            W = W_all
            c_h = c_all

        S = np.asarray(self.whitener_, dtype=np.float64)  # (n_comp, n_ch)
        desphere = np.asarray(self.dewhitener_, dtype=np.float64)  # (n_ch, n_comp)
        mean = np.asarray(self.mean_, dtype=np.float64)  # (n_ch,)
        data_scale = float(self.data_scale)

        n_components = W.shape[0]
        n_channels = S.shape[1]

        info_ch_names = list(info["ch_names"])
        if len(info_ch_names) < n_channels:
            raise ValueError(
                f"info has {len(info_ch_names)} channels, fewer than the {n_channels} "
                "channels in the AMICA result."
            )
        ch_names = info_ch_names[:n_channels]
        if len(info_ch_names) > n_channels:
            try:
                import mne

                picked_info = (
                    mne.pick_info(info, np.arange(n_channels))
                    if isinstance(info, mne.Info)
                    else info
                )
            except ImportError:
                picked_info = info
        else:
            picked_info = info

        # Combined transform: sources = (W @ S) @ (data_scale * x - (mean + desphere @ c_h))
        WS = W @ S  # (n_comp, n_ch)

        # Reduced QR: WS.T = Q @ R  =>  WS = R.T @ Q.T
        Q, R = np.linalg.qr(WS.T, mode="reduced")  # Q: (n_ch, n_comp), R: (n_comp, n_comp)
        pca_components = Q.T  # (n_comp, n_ch) orthonormal rows
        unmixing = R.T  # (n_comp, n_comp), operates directly on Q.T @ x_centered

        # Complete Q.T to a full (n_ch, n_ch) orthonormal basis so MNE's apply()
        # preserves the orthogonal PCA residual when n_components < n_channels.
        if n_components < n_channels:
            U_full, _, _ = np.linalg.svd(Q, full_matrices=True)
            pca_full = np.vstack([pca_components, U_full[:, n_components:].T])
        else:
            pca_full = pca_components

        pca_mean = mean + desphere @ c_h
        pre_whitener = np.full((n_channels, 1), 1.0 / data_scale, dtype=np.float64)
        pca_explained_variance = np.ones(n_channels, dtype=np.float64)

        return build_mne_ica(
            info=picked_info,
            ch_names=ch_names,
            pre_whitener=pre_whitener,
            pca_components=pca_full,
            pca_mean=pca_mean,
            pca_explained_variance=pca_explained_variance,
            unmixing_matrix=unmixing,
            n_components=n_components,
            n_iter=self.n_iter,
            current_fit="raw",
            amica_result=self,
            model_index=model_idx,
        )


def _array_gpu_device(arr: Any) -> Any:
    """Return the single concrete GPU device holding ``arr``, or None."""
    if not (HAS_JAX and isinstance(arr, jax.Array) and not isinstance(arr, jax.core.Tracer)):
        return None
    try:
        devices = arr.devices()
    except Exception:
        return None
    if len(devices) == 1:
        dev = next(iter(devices))
        if getattr(dev, "platform", "") in ("gpu", "cuda", "rocm"):
            return dev
    return None


def _gpu_memory_budget_bytes(
    memory_fraction: float = 0.25,
    *,
    device: Any = None,
) -> float | None:
    """Free VRAM (bytes) x memory_fraction on the target GPU, or None.

    When ``device`` is provided, queries that GPU device's ``memory_stats()``
    directly; otherwise falls back to the first GPU device in ``jax.devices()``.
    Returns None when JAX is unavailable, no GPU device is present, or the
    backend does not expose memory_stats() (e.g. some ROCm / older jaxlib).
    The caller falls back to the system-RAM (psutil) path in that case.
    """
    target = device
    if target is None:
        try:
            gpus = [
                d for d in jax.devices() if getattr(d, "platform", "") in ("gpu", "cuda", "rocm")
            ]
        except Exception:
            return None
        if not gpus:
            return None
        target = gpus[0]
    try:
        stats = target.memory_stats()
    except Exception:
        return None
    if not stats:
        return None
    limit = stats.get("bytes_limit")
    if limit is None:
        return None
    in_use = int(stats.get("bytes_in_use", 0) or 0)
    free = max(0, int(limit) - in_use)
    return float(free) * memory_fraction


def _active_device_is_gpu() -> bool:
    """True when JAX's active default device is a GPU."""
    default_dev = getattr(jax.config, "jax_default_device", None) if HAS_JAX else None
    if default_dev is not None:
        return getattr(default_dev, "platform", "") in ("gpu", "cuda", "rocm")
    try:
        return any(getattr(d, "platform", "") in ("gpu", "cuda", "rocm") for d in jax.devices())
    except Exception:
        return False


# Preferred CPU block, in samples. Blocking the time axis is not a memory-for-
# speed trade on CPU -- it wins on both, because the per-mixture intermediates
# fit in cache at this size and the whole recording never did. Measured on a
# 6-core laptop, float64, n_mix=3, against full batch:
#
#   n_comp   full batch        block 4096      best block seen
#       16   1.001 GiB  9.2s   0.329  7.7s     4096
#       30   1.662 GiB 24.2s   0.368 21.3s     1024  (19.9s)
#       64   5.706 GiB 17.6s   0.611 14.1s     1024  (13.2s)
#       71   3.634 GiB 38.2s   0.547 33.6s    16384  (31.2s)
#
# No block size wins everywhere and the spread between them is 2-7%, against a
# 12-25% penalty for not blocking at all, so this picks a middle: within 7% of
# the best block on speed and 1.14x of it on memory at every shape measured,
# and better than full batch on both at all of them.
_CPU_TARGET_BLOCK = 4096


# Per-component hot-buffer multiplier for the register-resident GPU
# Pallas/Triton E-step. The kernel keeps all (n_comp, n_mix, B) mixture
# intermediates in registers; device hot buffers hold centered data_chunk, y, g
# (3 * n_comp), small per-tile stat accumulators (<= 0.23 * n_comp at n_mix=8,
# tile_b=256), and XLA scratch. Measured on an H100 MIG 3g.40gb (64 components
# x 785,328 samples, float64, n_mix=3): total peak VRAM including persistent
# data_white is 1.56 GiB = 4.17x one (n_comp, n_samples) array (~3.17x hot
# temporaries). Using 5 * n_comp (+ 1 scalar for sample_weight) estimates
# ~1.88 GiB for that shape — conservative even relative to total peak, well
# inside the 4 GiB hot-buffer cap (selecting full-batch), while still chunking
# very large recordings (e.g., 128 x 5M float64 -> ~23.9 GiB -> ~838k/chunk).
_PALLAS_GPU_BUFFER_MULT = 5


def _choose_chunk_size_with_source(
    n_samples: int,
    n_components: int,
    n_mix_comps: int,
    dtype: np.dtype[Any] | None = None,
    memory_fraction: float = 0.25,
    device: str | None = None,
    prefer_blocking: bool = False,
    *,
    num_models: int = 1,
    estep: str = "fused",
    gpu_device: Any = None,
) -> tuple[int, bool]:
    """Return ``(chunk_size, used_pallas_estimate)`` within available memory."""
    dtype_size = np.dtype(np.float64 if dtype is None else dtype).itemsize
    on_gpu = (device == "gpu") or (device is None and _active_device_is_gpu())

    budget = None
    budget_source = "system-RAM"
    if on_gpu:
        gpu_budget = (
            _gpu_memory_budget_bytes(memory_fraction, device=gpu_device)
            if gpu_device is not None
            else _gpu_memory_budget_bytes(memory_fraction)
        )
        if gpu_budget is not None:
            budget = min(gpu_budget, 4.0 * 1024**3)
            budget_source = "GPU-VRAM"
    if budget is None:
        try:
            import psutil

            avail = psutil.virtual_memory().available
            budget = min(float(avail) * memory_fraction, 4.0 * 1024**3)
        except Exception:
            budget = 2.0 * 1024**3  # 2 GiB fallback

    eff_nmix = n_mix_comps * max(1, num_models)
    xla_bytes_per_sample = int((1 + 2 * n_components + 11 * n_components * eff_nmix) * dtype_size)

    use_pallas = on_gpu and pallas_estep_eligible_for_shape(
        n_samples, n_mix_comps, estep=estep, num_models=num_models
    )
    used_pallas = False
    if use_pallas:
        pallas_bytes_per_sample = int((1 + _PALLAS_GPU_BUFFER_MULT * n_components) * dtype_size)
        pallas_max_chunk = int(budget // pallas_bytes_per_sample)
        if pallas_max_chunk >= _PALLAS_TILE_B:
            bytes_per_sample = pallas_bytes_per_sample
            max_chunk = pallas_max_chunk
            used_pallas = True
        else:
            # A chunk shorter than _PALLAS_TILE_B falls back to XLA at runtime,
            # so size it against the XLA footprint instead.
            bytes_per_sample = xla_bytes_per_sample
            max_chunk = int(budget // bytes_per_sample)
    else:
        bytes_per_sample = xla_bytes_per_sample
        max_chunk = int(budget // bytes_per_sample)

    if max_chunk < 1:
        raise MemoryError(
            f"Cannot fit even 1 sample in {budget / 1024**3:.1f} GiB {budget_source} budget. "
            f"Per-sample cost: {bytes_per_sample / 1024:.1f} KB."
        )

    chunk = min(n_samples, max_chunk)
    if prefer_blocking and not on_gpu:
        from ._cpu_parallel import resolve_cpu_target_block

        target_block = resolve_cpu_target_block(_CPU_TARGET_BLOCK)
        # Deliberately below what memory alone would allow: the measurements in
        # _CPU_TARGET_BLOCK say a block this size is both smaller and faster than
        # whatever the budget would have permitted. The usual "chunk looks too
        # small" warning would fire on every such fit, so the meaningful warning
        # here is the other one: memory so tight that even the target is out of
        # reach, which the user can actually act on.
        if chunk < target_block:
            logger.warning(
                "Memory budget (%s) allows only %d samples per block, below the "
                "%d this fit would otherwise use. Close other processes or "
                "reduce n_components if the fit is slow.",
                budget_source,
                chunk,
                target_block,
            )
        return min(chunk, target_block), False

    min_chunk = min(max(8192, n_components * 32), n_samples)
    if chunk < min_chunk:
        logger.warning(
            "Auto chunk_size %d (from %s budget) is below recommended minimum %d. "
            "Free memory or reduce n_components to avoid very small chunks.",
            chunk,
            budget_source,
            min_chunk,
        )
    return chunk, used_pallas


def _choose_chunk_size(
    n_samples: int,
    n_components: int,
    n_mix_comps: int,
    dtype: np.dtype[Any] | None = None,
    memory_fraction: float = 0.25,
    device: str | None = None,
    prefer_blocking: bool = False,
    *,
    num_models: int = 1,
    estep: str = "fused",
    gpu_device: Any = None,
) -> int:
    """Return chunk_size that keeps hot-buffer allocation within available memory.

    Hot buffers per chunk for the XLA fused E-step: y and g (n_comp x B each)
    plus the per-mixture intermediates, which are ``n_comp x n_mix x B`` tensors
    (scaled by ``num_models`` for multi-model fits).

    The per-mixture coefficient is measured, not assumed. Compiling the E-step
    over a grid of (n_comp, n_mix) and reading XLA's own
    ``memory_analysis().temp_size_in_bytes`` gives 10.0 to 11.3 doubles per
    ``n_comp x n_mix`` per sample, stable across n_comp; 11 covers the grid
    without understating it anywhere (predicted/actual 1.02 to 1.31).

    It was previously 5 with a 1.2 fudge factor, which understated the real cost
    by 1.66x at n_mix=3 -- so a budget meant to cap the hot buffers was overshot
    by two thirds, and auto-chunking declined to engage on machines where it was
    needed. The 11 already errs high, so the fudge factor is gone.

    When the single-model register-resident GPU Pallas/Triton E-step kernel is
    eligible (GPU device, ``estep == "auto"``, ``num_models == 1``,
    ``1 <= n_mix_comps <= _PALLAS_MAX_MIX``, ``n_samples >= _PALLAS_TILE_B``,
    and Pallas/Triton support is available), those ``(n_comp, n_mix, B)``
    intermediates stay in on-chip registers rather than device memory. The
    per-sample estimate then uses ``(1 + _PALLAS_GPU_BUFFER_MULT * n_components)``
    elements per sample instead, falling back to the XLA estimate if the
    resulting chunk would be smaller than ``_PALLAS_TILE_B`` (where runtime
    dispatch itself falls back to XLA).

    For ``num_models > 1``, auto-chunking intentionally keeps the XLA memory
    estimate even though the EM loop uses the multi-model Pallas GPU kernels:
    post-fit :func:`~jamica.multimodel.compute_model_posteriors` and
    sample-rejection :func:`~jamica.multimodel.compute_model_sample_loglik`
    still run XLA (~0.56x XLA = 14.6-21.7 GiB full-batch on 64 x 785,328
    float64, ~4.6x above the Pallas EM peak), so chunking against XLA bounds
    the whole fit's peak VRAM safely.

    This counts the per-chunk temporaries only. ``data_white`` itself is live for
    the whole fit and is not part of what a chunk size can bound.

    ``prefer_blocking`` additionally caps the result at ``_CPU_TARGET_BLOCK`` on
    CPU, so blocking happens because it is faster and smaller, not only when
    memory runs short. It is off by default and never applies on GPU, where the
    block size is a VRAM question and small blocks would cost kernel launches.

    Memory budget source:
      - On GPU (``device='gpu'`` or auto-detected), the budget is derived from
        the target GPU device's free VRAM via ``memory_stats()`` (using
        ``gpu_device`` when provided, else ``jax.devices()[0]``). This prevents
        the OOM that a system-RAM estimate would cause on a consumer GPU.
      - On CPU (or when VRAM stats are unavailable), the budget is system RAM
        via psutil, falling back to a 2 GiB budget when psutil is missing.

    The budget is capped at 4 GiB of hot buffers either way. Returns n_samples
    when everything fits (caller treats as full-batch).
    """
    chunk, _ = _choose_chunk_size_with_source(
        n_samples,
        n_components,
        n_mix_comps,
        dtype=dtype,
        memory_fraction=memory_fraction,
        device=device,
        prefer_blocking=prefer_blocking,
        num_models=num_models,
        estep=estep,
        gpu_device=gpu_device,
    )
    return chunk


class Amica:
    """Native JAX implementation of AMICA algorithm.

    Adaptive Mixture Independent Component Analysis (AMICA) performs ICA
    with adaptive source density modeling using mixtures of generalized
    Gaussians.

    Parameters
    ----------
    config : AmicaConfig, optional
        Configuration object with all algorithm parameters.
        If None, uses default configuration.
    random_state : int | numpy.random.RandomState | numpy.random.Generator | None
        Random state controlling initialization. An integer creates the same
        fresh generator on every fit. A ``RandomState`` or ``Generator`` is
        consumed in place, following NumPy's stateful-object semantics.

    Attributes
    ----------
    config : AmicaConfig
        Algorithm configuration.
    result_ : AmicaResult
        Fitted model (available after calling fit).

    Examples
    --------
    >>> from jamica import Amica, AmicaConfig
    >>> config = AmicaConfig(max_iter=500, num_mix_comps=3)
    >>> amica = Amica(config, random_state=42)
    >>> result = amica.fit(data)  # data: (n_channels, n_samples)
    >>> activations = (
    ...     result.unmixing_matrix_white_ @ result.whitener_ @ (data - result.mean_[:, None])
    ... )

    Notes
    -----
    The AMICA algorithm was developed by Jason Palmer at UCSD.
    This is a native Python/JAX implementation for GPU acceleration.

    References
    ----------
    .. [1] Palmer et al. (2008). Newton method for the ICA mixture model.
           Proc. IEEE ICASSP.
    .. [2] Palmer et al. (2011). AMICA: An adaptive mixture of independent
           component analyzers with shared components. UCSD Technical Report.
    """

    def __init__(
        self,
        config: AmicaConfig | None = None,
        random_state: RandomStateLike = None,
    ):
        _validate_random_state(random_state)
        self.config = config if config is not None else AmicaConfig()
        self.random_state = random_state
        # Retained for compatibility with the existing estimator attribute.
        # Initialization itself is NumPy-based; non-integer RNG objects cannot
        # be represented by a JAX key and use this inert fallback key instead.
        key_seed = int(random_state) % (2**32) if isinstance(random_state, (int, np.integer)) else 0
        self.rng = jax.random.PRNGKey(key_seed)
        self.result_: AmicaResult | None = None

    def get_params(self, deep: bool = True) -> dict:
        """Get parameters for this estimator.

        Parameters
        ----------
        deep : bool, default=True
            If True, will return the parameters for this estimator and
            contained subobjects that are estimators.

        Returns
        -------
        params : dict
            Parameter names mapped to their values.
        """
        return {"config": self.config, "random_state": self.random_state}

    def set_params(self, **params) -> Amica:
        """Set the parameters of this estimator.

        Parameters
        ----------
        **params : dict
            Estimator parameters.

        Returns
        -------
        self : Amica
            Estimator instance.
        """
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
        return self

    def fit_transform(self, X: np.ndarray, y=None) -> np.ndarray:
        """Fit to data, then transform it.

        Parameters
        ----------
        X : np.ndarray, shape (n_channels, n_samples)
            Input data.
        y : None
            Ignored.

        Returns
        -------
        X_new : np.ndarray, shape (n_components, n_samples)
            Transformed data.
        """
        self.fit(X)
        return self.transform(X)

    def fit(
        self,
        data: np.ndarray,
        init_mean: np.ndarray | None = None,
        init_sphere: np.ndarray | None = None,
        init_weights: np.ndarray | None = None,
        init_params: dict | None = None,
    ) -> AmicaResult:
        """Fit AMICA model to data.

        Parameters
        ----------
        data : np.ndarray, shape (n_channels, n_samples)
            Input EEG/MEG data. Should be high-pass filtered.
        init_mean : np.ndarray, optional
            Precomputed mean vector to use instead of computing from data.
        init_sphere : np.ndarray, optional
            Precomputed sphering matrix to use instead of computing from data.
        init_weights : np.ndarray, optional
            Precomputed unmixing matrix (W) to use for initialization.
        init_params : dict, optional
            Dictionary containing initial values for 'alpha', 'mu', 'beta',
            'rho', and optionally 'A' (whitened mixing matrix matching
            ``init_weights`` to avoid ``pinv(W)`` round-trip error when
            resuming from a checkpoint).

        Returns
        -------
        result : AmicaResult
            Fitted model containing mixing/unmixing matrices and
            all model parameters.
        """
        _input_device = None
        if HAS_JAX and isinstance(data, jax.Array) and not isinstance(data, jax.core.Tracer):
            try:
                _devs = data.devices()
                if len(_devs) == 1:
                    _input_device = next(iter(_devs))
            except Exception:
                _input_device = None
        if _input_device is not None and getattr(jax.config, "jax_default_device", None) is None:
            with jax.default_device(_input_device):
                return self._fit_on_device(
                    data,
                    init_mean=init_mean,
                    init_sphere=init_sphere,
                    init_weights=init_weights,
                    init_params=init_params,
                )
        return self._fit_on_device(
            data,
            init_mean=init_mean,
            init_sphere=init_sphere,
            init_weights=init_weights,
            init_params=init_params,
        )

    def _fit_on_device(
        self,
        data: np.ndarray,
        init_mean: np.ndarray | None = None,
        init_sphere: np.ndarray | None = None,
        init_weights: np.ndarray | None = None,
        init_params: dict | None = None,
    ) -> AmicaResult:
        # Multi-model (num_models > 1) is handled by a separate, fully-isolated
        # step path selected below; the single-model path is left untouched so
        # M=1 results stay bit-for-bit identical.

        # Guard against silently running a float64 or mixed fit in float32 when
        # JAX x64 has been explicitly disabled in the environment (e.g. JAX_ENABLE_X64=0).
        if self.config.dtype in ("float64", "mixed") and HAS_JAX and not jax.config.x64_enabled:
            raise RuntimeError(
                f"AmicaConfig(dtype={self.config.dtype!r}) requested, but JAX 64-bit precision is "
                "disabled (JAX_ENABLE_X64=0). Enable x64 or set AmicaConfig(dtype='float32')."
            )

        # Determine target JAX dtypes: "mixed" evaluates the E-step in float32
        # while keeping state, cross-block accumulation, and M-step in float64.
        is_mixed = self.config.dtype == "mixed"
        dtype = jnp.float32 if self.config.dtype == "float32" else jnp.float64
        estep_dtype = jnp.float32 if self.config.dtype in ("float32", "mixed") else jnp.float64
        mixed_estep_arg = estep_dtype if is_mixed else None

        # Preprocessing usually done in float64 for stability, then cast to target dtype
        data = np.asarray(data, dtype=np.float64)
        if data.ndim != 2:
            raise ValueError(f"Data must be 2D, got shape {data.shape}")
        nan_count = int(np.isnan(data).sum())
        inf_count = int(np.isinf(data).sum())
        if nan_count or inf_count:
            raise ValueError(
                f"Input data contains non-finite values: {nan_count} NaN, {inf_count} Inf. "
                "Interpolate or remove bad channels/epochs before fitting."
            )

        # Check for potential unit mismatch (uV vs Volts)
        # Amica (and Engine parity) works best with Volts (std ~ 1e-5 to 1e-4)
        # If std > 0.5, assume uV or similar large unit and auto-scale.
        scaling_factor = 1.0
        data_std = np.std(data)
        if data_std > 1e2:
            # Very large values suggest microvolts or similar units.
            # EEG in Volts: std ~ 1e-5 to 1e-4. In uV: std ~ 10 to 100.
            scaling_factor = 1.0 / data_std
            logger.info(
                "Data std (%.2e) very large. Auto-scaling by %.2e for stability.",
                data_std,
                scaling_factor,
            )
            data = data * scaling_factor

        n_channels, n_samples = data.shape
        logger.info(
            "Fitting %d channels x %d samples using %s", n_channels, n_samples, self.config.dtype
        )

        # Determine number of components
        if self.config.pcakeep is not None:
            n_components = min(self.config.pcakeep, n_channels)
        else:
            n_components = n_channels

        # Resolve experimental CPU parallelism before sphering so host-device
        # sharding can whiten directly into per-device shards without allocating
        # an unsharded full-recording copy of data_white.
        from ._cpu_parallel import (
            apply_sphering_sharded_cpu,
            make_cpu_shard_mesh,
            replicate_on_mesh,
            resolve_cpu_parallel_config,
            resolve_sharded_block_size,
        )

        _cpu_par_cfg = resolve_cpu_parallel_config()
        _multimodel = self.config.num_models > 1
        _want_cpu_shard = (
            HAS_JAX
            and _cpu_par_cfg.mode == "shard_map"
            and not _active_device_is_gpu()
            and not _multimodel
            and self.config.estep != "classic"
            and not self.config.do_reject
        )
        _shard_mesh = (
            make_cpu_shard_mesh(_cpu_par_cfg.parallel_p) if _want_cpu_shard else None
        )
        if _shard_mesh is not None and n_samples < _shard_mesh.size:
            _shard_mesh = None

        # ========== Preprocessing ==========
        logger.info("Preprocessing (mean removal, sphering)...")
        data_white, mean, sphere, desphere, n_components, eigenvalues = preprocess_data(
            data,
            do_mean=self.config.do_mean,
            do_sphere=self.config.do_sphere,
            pcakeep=self.config.pcakeep,
            mineig=self.config.mineig,
            sphere_type=self.config.sphere_type,
            init_mean=init_mean,
            init_sphere=init_sphere,
            apply_transform=(_shard_mesh is None),
        )

        # Compute log |det(S)| from kept eigenvalues with a scale-aware floor
        eig_arr = np.asarray(eigenvalues[:n_components], dtype=np.float64)
        max_eig = float(np.max(eig_arr)) if eig_arr.size > 0 else 0.0
        eff_mineig = max(self.config.mineig * max_eig, np.finfo(np.float64).tiny)
        safe_eigs = np.maximum(eig_arr, eff_mineig)
        self.log_det_sphere = float(-0.5 * np.sum(np.log(safe_eigs)))

        log_det_sphere = self.log_det_sphere

        logger.info("Using %d components", n_components)

        # ========== Initialize Parameters ==========
        W, A, alpha, mu, beta, rho, c, gm = self._initialize_params(
            n_components,
            self.config.num_mix_comps,
            self.config.num_models,
            dtype=dtype,
            init_weights=init_weights,
            init_params=init_params,
        )

        # Initialize canonical learning-rate & convergence schedule state
        sched_cfg = make_schedule_config(self.config)
        sched_state = make_initial_schedule_state(self.config, dtype=dtype)

        # ========== Main EM Loop ==========
        LL: list[float] = []
        iteration_times: list[float] = []
        elapsed_times: list[float] = []
        converged = False
        newton_count = 0  # Track how many iterations actually used Newton
        natgrad_fallback_count = 0  # Track Newton fallbacks
        start_time = time.perf_counter()

        # Sample rejection state (single-model likelihood rejection)
        rej_count = 0  # Number of rejection passes done
        n_samples_orig = n_samples  # mask is indexed over these samples
        good_mask = None  # bool (n_samples_orig,), lazily created on the first rejection
        sample_weight_jax = None  # jnp 0/1 mask passed to the M=1 step; None = no rejection

        # Convert config flags to static arguments once
        do_newton_static = self.config.do_newton
        update_c_static = self.config.resolve_update_c()
        do_sphere_static = self.config.do_sphere
        doscaling_static = self.config.doscaling
        update_alpha_static = self.config.update_alpha
        update_mu_static = self.config.update_mu
        update_beta_static = self.config.update_beta
        update_rho_static = self.config.update_rho
        rho_mode_static = resolve_rho_mode(rho, update_rho_static)

        # Ensure initial state and whitened data are JAX arrays on their target
        # device before resolving auto chunk size or kernel dispatch.
        _data_rem = None
        _n_samples_total: int | None = None
        if _shard_mesh is not None:
            _n_samples_total = n_samples
            target_data_dtype = estep_dtype if is_mixed else dtype
            data_white, _data_rem, data_sum_np = apply_sphering_sharded_cpu(
                data, mean, sphere, _shard_mesh, target_data_dtype
            )
            W, A, c, alpha, mu, beta, rho, gm, data_sum_unweighted, sched_state = replicate_on_mesh(
                (
                    np.asarray(W, dtype=np.dtype(jnp.dtype(dtype))),
                    np.asarray(A, dtype=np.dtype(jnp.dtype(dtype))),
                    np.asarray(c, dtype=np.dtype(jnp.dtype(dtype))),
                    np.asarray(alpha, dtype=np.dtype(jnp.dtype(dtype))),
                    np.asarray(mu, dtype=np.dtype(jnp.dtype(dtype))),
                    np.asarray(beta, dtype=np.dtype(jnp.dtype(dtype))),
                    np.asarray(rho, dtype=np.dtype(jnp.dtype(dtype))),
                    np.asarray(gm, dtype=np.dtype(jnp.dtype(dtype))),
                    np.asarray(data_sum_np, dtype=np.dtype(jnp.dtype(dtype))),
                    sched_state,
                ),
                _shard_mesh,
            )
        else:
            W = jnp.asarray(W, dtype=dtype)
            A = jnp.asarray(A, dtype=dtype)
            c = jnp.asarray(c, dtype=dtype)
            alpha = jnp.asarray(alpha, dtype=dtype)
            mu = jnp.asarray(mu, dtype=dtype)
            beta = jnp.asarray(beta, dtype=dtype)
            rho = jnp.asarray(rho, dtype=dtype)
            gm = jnp.asarray(gm, dtype=dtype)
            if is_mixed:
                # Accumulate unweighted data sum in float64 before narrowing data_white to float32.
                data_sum_unweighted = jnp.asarray(
                    np.sum(data_white, axis=1, dtype=np.float64), dtype=dtype
                )
                data_white = jnp.asarray(data_white, dtype=estep_dtype)
            else:
                data_white = jnp.asarray(data_white, dtype=dtype)
                # Precompute the unweighted whitened-data sum once for single-model
                # fused steps instead of reducing data_white on every iteration.
                data_sum_unweighted = jnp.sum(data_white, axis=1)

        # Size auto-chunking and resolve fused E-step kernel dispatch from the
        # actual device of data_white so CPU-placed fits on GPU hosts use CPU
        # cache blocking, system-RAM sizing, and never compile the GPU kernel.
        _data_on_gpu = array_is_on_gpu(data_white)
        _chunk_device = "gpu" if _data_on_gpu else "cpu"
        _gpu_device = _array_gpu_device(data_white) if _data_on_gpu else None

        # Resolve effective chunk size once (avoids psutil/memory_stats calls each
        # iteration). Pass the actual compute dtype so float32 gets a
        # correspondingly larger chunk, and size against the device holding
        # data_white (its VRAM on GPU, or system RAM on CPU).
        _cfg_cs = self.config.chunk_size
        _eff_chunk_size: int | None
        _eff_xla_pass_chunk_size: int | None
        if _cfg_cs == "auto":
            _chunk_dtype = np.dtype(
                np.float32 if self.config.dtype in ("float32", "mixed") else np.float64
            )
            # Both single-model and multi-model fused paths block inside a single
            # compiled graph (fori_loop), so CPU cache blocking applies to both
            # unless the eager classic escape hatch is requested.
            _eff_chunk_size, _used_pallas_chunk_estimate = _choose_chunk_size_with_source(
                n_samples,
                n_components,
                self.config.num_mix_comps,
                dtype=_chunk_dtype,
                device=_chunk_device,
                prefer_blocking=(self.config.estep != "classic"),
                num_models=self.config.num_models,
                estep=self.config.estep,
                gpu_device=_gpu_device,
            )
            if _eff_chunk_size >= n_samples:
                _eff_chunk_size = None  # everything fits — full batch
            else:
                logger.info("Auto chunk_size: %d samples", _eff_chunk_size)

            # Auxiliary XLA passes — sample-rejection log-likelihood passes
            # (single-model and multi-model) and post-fit multi-model posteriors
            # — always run on the XLA path in state dtype (float32 for float32,
            # float64 for float64 and mixed). Recompute their chunk size
            # whenever their path (XLA vs kernel) or dtype differs from what
            # sized the E-step, and only when at least one pass will actually run.
            _eff_xla_pass_chunk_size = _eff_chunk_size
            _xla_pass_dtype = np.dtype(np.float32 if self.config.dtype == "float32" else np.float64)
            if (self.config.do_reject or self.config.num_models > 1) and (
                _used_pallas_chunk_estimate or _xla_pass_dtype != _chunk_dtype
            ):
                _xla_cs = _choose_chunk_size(
                    n_samples,
                    n_components,
                    self.config.num_mix_comps,
                    dtype=_xla_pass_dtype,
                    device=_chunk_device,
                    prefer_blocking=False,
                    num_models=self.config.num_models,
                    estep="fused",
                    gpu_device=_gpu_device,
                )
                _eff_xla_pass_chunk_size = None if _xla_cs >= n_samples else _xla_cs
        elif isinstance(_cfg_cs, int):
            _eff_chunk_size = _cfg_cs
            _eff_xla_pass_chunk_size = _cfg_cs
        else:
            _eff_chunk_size = None  # None = full batch
            _eff_xla_pass_chunk_size = None
        # Experimental CPU block-parallelism adjustments (strictly single-model
        # CPU + JAX fused path; never modifies GPU or NumPy paths).
        _cpu_parallel_blocks = 1
        if (
            HAS_JAX
            and not _data_on_gpu
            and not _multimodel
            and self.config.estep != "classic"
        ):
            if _shard_mesh is not None:
                _eff_chunk_size = resolve_sharded_block_size(
                    _eff_chunk_size,
                    n_samples // _shard_mesh.size,
                    _shard_mesh.size,
                    override=_cpu_par_cfg.block_size_override,
                )
            elif _cpu_par_cfg.mode == "vmap":
                _cpu_parallel_blocks = _cpu_par_cfg.parallel_p
                if _cpu_parallel_blocks > 1 and _eff_chunk_size is not None:
                    if _cpu_par_cfg.block_size_override is not None:
                        _eff_chunk_size = _cpu_par_cfg.block_size_override
                    else:
                        _eff_chunk_size = max(1, _eff_chunk_size // _cpu_parallel_blocks)

        # Recorded so a caller can tell what actually ran: "auto" resolving to
        # full batch and an explicit full batch are very different memory
        # profiles, and nothing else distinguishes them after the fact.
        self.effective_chunk_size_ = _eff_chunk_size
        _fused_estep_static = (
            "fused" if (self.config.estep == "auto" and not _data_on_gpu) else self.config.estep
        )

        # Likelihood rejection passes a per-sample good-mask as the trailing
        # `sample_weight` kwarg; the single-model fused/chunked AND the multimodel
        # paths use it (a None mask = no rejection; classic rejects a non-None mask).
        _supports_newton_skip = self.config.estep != "classic"
        _step_fn: Callable[..., Any]
        if _eff_chunk_size is not None:
            if _multimodel:
                if self.config.estep == "classic":
                    _fn: Callable[..., Any] = _amica_step_multimodel_chunked
                    _extra: dict[str, Any] = {"chunk_size": _eff_chunk_size}
                else:
                    _fn = _amica_step_multimodel
                    _extra = {
                        "block_size": _eff_chunk_size,
                        "rho_mode": rho_mode_static,
                        "estep_dtype": mixed_estep_arg,
                        "estep": _fused_estep_static,
                    }
            elif self.config.estep == "classic":
                # Escape hatch: the eager Python-loop chunked path, kept as the
                # reference the blocked graph is checked against.
                _fn = _amica_step_chunked
                _extra = {"chunk_size": _eff_chunk_size}
            else:
                # Chunked single-model path blocks the time axis *inside* the
                # fused graph. Same blocks and same accumulation order as
                # _amica_step_chunked -- the sufficient statistics come out
                # bit-identical -- but one compiled program and one dispatch per
                # iteration instead of one per block.
                _fn = _amica_step_fused
                _extra = {
                    "block_size": _eff_chunk_size,
                    "rho_mode": rho_mode_static,
                    "estep_dtype": mixed_estep_arg,
                    "estep": _fused_estep_static,
                    "data_sum_unweighted": data_sum_unweighted,
                    "parallel_blocks": _cpu_parallel_blocks,
                    "shard_mesh": _shard_mesh,
                    "data_rem": _data_rem,
                    "n_samples_total": _n_samples_total,
                }
            _step_fn = partial(_fn, **_extra, sched_cfg=sched_cfg)
        elif _multimodel:
            # Full-batch multi-model: v-weighted per-model E/M-step; a rejection mask
            # is applied globally across models (folded into the per-sample posteriors).
            _step_fn = partial(
                _amica_step_multimodel,
                rho_mode=rho_mode_static,
                estep_dtype=mixed_estep_arg,
                estep=_fused_estep_static,
                sched_cfg=sched_cfg,
            )
        elif self.config.estep == "classic":
            # Full-batch single-model classic path: parity oracle / exact-reproduction
            # escape hatch. Rejects a non-None sample_weight mask explicitly.
            def _step_fn(*args, sample_weight=None, sched_state):
                if sample_weight is not None:
                    raise NotImplementedError(
                        "Likelihood-based sample rejection requires the fused "
                        "E-step (estep='auto' or 'fused'); it is not implemented "
                        "for estep='classic'."
                    )
                return _amica_step(*args, sched_state=sched_state, sched_cfg=sched_cfg)
        else:
            # Full-batch single-model fused ("auto" or "fused"): numerically
            # equivalent to classic (matches to ~1e-15 per step) but computes
            # responsibilities once.
            _step_fn = partial(
                _amica_step_fused,
                rho_mode=rho_mode_static,
                estep_dtype=mixed_estep_arg,
                estep=_fused_estep_static,
                data_sum_unweighted=data_sum_unweighted,
                sched_cfg=sched_cfg,
                parallel_blocks=_cpu_parallel_blocks,
                shard_mesh=_shard_mesh,
                data_rem=_data_rem,
                n_samples_total=_n_samples_total,
            )

        _scan_steps = _SCAN_BLOCK_STEPS
        _scan_fn: Callable[..., Any] | None = None
        if HAS_JAX and self.config.estep != "classic" and _scan_steps > 1:
            if _multimodel:
                _scan_fn = partial(
                    _amica_scan_multimodel,
                    block_size=_eff_chunk_size,
                    rho_mode=rho_mode_static,
                    estep_dtype=mixed_estep_arg,
                    estep=_fused_estep_static,
                    sched_cfg=sched_cfg,
                )
            else:
                _scan_fn = partial(
                    _amica_scan_fused,
                    block_size=_eff_chunk_size,
                    rho_mode=rho_mode_static,
                    estep_dtype=mixed_estep_arg,
                    estep=_fused_estep_static,
                    data_sum_unweighted=data_sum_unweighted,
                    sched_cfg=sched_cfg,
                    parallel_blocks=_cpu_parallel_blocks,
                    shard_mesh=_shard_mesh,
                    data_rem=_data_rem,
                    n_samples_total=_n_samples_total,
                )

        def _as_i32_scalar(val: int):
            arr = jnp.asarray(val, dtype=jnp.int32)
            return replicate_on_mesh(arr, _shard_mesh) if _shard_mesh is not None else arr

        iteration = 0
        compiled_scan_keys: set[tuple[bool, bool]] = set()
        while iteration < self.config.max_iter:
            steps_before_boundary = (
                _steps_until_scan_boundary(
                    iteration,
                    self.config.max_iter,
                    do_newton=do_newton_static,
                    newt_start=self.config.newt_start,
                    do_reject=self.config.do_reject,
                    rejstart=self.config.rejstart,
                    rejint=self.config.rejint,
                    rej_count=rej_count,
                    numrej=self.config.numrej,
                    has_checkpoint=self.config.outdir is not None,
                    writestep=self.config.writestep,
                )
                if _scan_fn is not None
                else 0
            )
            if _scan_fn is not None and steps_before_boundary >= 1:
                block_start = time.perf_counter()
                in_newton_phase = bool(
                    newton_active(do_newton_static, iteration, self.config.newt_start)
                )
                # Isolate first-call XLA compilation to a single iteration whenever
                # the compiled scan signature changes (fit start, Newton-phase entry,
                # or first masked iteration after sample rejection activates
                # sample_weight_jax) without compiling a separate single-step graph.
                scan_compile_key = (in_newton_phase, sample_weight_jax is not None)
                is_phase_compile_iter = scan_compile_key not in compiled_scan_keys
                compiled_scan_keys.add(scan_compile_key)
                n_steps_now = (
                    1 if is_phase_compile_iter else min(_scan_steps, steps_before_boundary)
                )
                (
                    W,
                    A,
                    c,
                    alpha,
                    mu,
                    beta,
                    rho,
                    gm,
                    sched_state,
                    history,
                ) = _scan_fn(
                    W,
                    A,
                    c,
                    alpha,
                    mu,
                    beta,
                    rho,
                    gm,
                    data_white,
                    log_det_sphere,
                    self.config.newt_start,
                    _as_i32_scalar(iteration),
                    self.config.invsigmin,
                    self.config.invsigmax,
                    self.config.minrho,
                    self.config.maxrho,
                    do_newton_static,
                    update_c_static,
                    do_sphere_static,
                    doscaling_static,
                    update_alpha_static,
                    update_mu_static,
                    update_beta_static,
                    update_rho_static,
                    sample_weight=sample_weight_jax,
                    compute_newton=in_newton_phase,
                    sched_state=sched_state,
                    n_steps=_as_i32_scalar(n_steps_now),
                    block_steps=_scan_steps,
                )
                ll_h, is_good_h, newton_used_h, should_stop_h, ran_h, lrate_h = history
                ll_np = np.asarray(ll_h)
                is_good_np = np.asarray(is_good_h)
                newton_used_np = np.asarray(newton_used_h)
                should_stop_np = np.asarray(should_stop_h)
                ran_np = np.asarray(ran_h)
                lrate_np = np.asarray(lrate_h)
                block_end = time.perf_counter()

                n_ran = int(np.sum(ran_np))
                per_iter = (block_end - block_start) / max(n_ran, 1)
                block_offset = block_start - start_time

                for k in range(n_ran):
                    iter_k = iteration + k
                    iter_elapsed = block_offset + (k + 1) * per_iter
                    is_good_val = bool(is_good_np[k])
                    ll_val = float(ll_np[k])
                    newton_used_val = bool(newton_used_np[k])
                    should_stop_val = bool(should_stop_np[k])
                    lrate_val = float(lrate_np[k])

                    if not is_good_val:
                        if iter_k % 10 == 0:
                            logger.warning(
                                "Iter %d: NaN/Inf detected, reducing lrate to %.2e",
                                iter_k,
                                lrate_val,
                            )
                        iteration_times.append(per_iter)
                        elapsed_times.append(iter_elapsed)
                        continue

                    LL.append(ll_val)

                    if should_stop_val:
                        logger.info("Converged at iteration %d (LL = %.6f)", iter_k, ll_val)
                        converged = True
                        iteration_times.append(per_iter)
                        elapsed_times.append(iter_elapsed)
                        break

                    if in_newton_phase:
                        if newton_used_val:
                            newton_count += 1
                        else:
                            natgrad_fallback_count += 1

                    if iter_k % 10 == 0:
                        if in_newton_phase:
                            mode = "N" if newton_used_val else "ng"
                            logger.info(
                                "Iter %4d: LL = %.6f, lrate = %.2e [%s]",
                                iter_k,
                                ll_val,
                                lrate_val,
                                mode,
                            )
                        else:
                            logger.info(
                                "Iter %4d: LL = %.6f, lrate = %.2e",
                                iter_k,
                                ll_val,
                                lrate_val,
                            )

                    iteration_times.append(per_iter)
                    elapsed_times.append(iter_elapsed)

                iteration += n_ran
                if converged:
                    break
                continue

            iter_start = time.perf_counter()

            # If a rejection round is scheduled on this iteration, evaluate
            # per-sample log-likelihoods on the pre-update parameters (before
            # _step_fn updates/donates state buffers), then apply the updated
            # mask after the M-step so it takes effect on the next iteration.
            do_reject_now = rejection_due(
                self.config.do_reject,
                iteration,
                self.config.rejstart,
                self.config.rejint,
                rej_count,
                self.config.numrej,
            )
            pending_sample_lls = None
            if do_reject_now:
                # Per-sample TOTAL LL over ALL samples (data space). M>1 = the mixture LL
                # logsumexp_h[log gm_h + log p(x_t|h)]; M=1 = the single-model LL.
                if self.config.num_models == 1:
                    pending_sample_lls = np.asarray(
                        _compute_single_sample_loglik(
                            data_white,
                            c,
                            W,
                            alpha,
                            mu,
                            beta,
                            rho,
                            log_det_sphere,
                            chunk_size=_eff_xla_pass_chunk_size,
                        )
                    )
                else:
                    from .multimodel import compute_model_sample_loglik

                    # Same (M, n_components, n_samples) XLA intermediate in state
                    # dtype as the post-fit posterior pass, sized on the same budget.
                    pending_sample_lls = np.asarray(
                        compute_model_sample_loglik(
                            data_white,
                            W,
                            c,
                            alpha,
                            mu,
                            beta,
                            rho,
                            gm,
                            log_det_sphere,
                            chunk_size=_eff_xla_pass_chunk_size,
                        )
                    )

            if _scan_fn is not None:
                in_newton_phase_single = bool(
                    newton_active(do_newton_static, iteration, self.config.newt_start)
                )
                compiled_scan_keys.add((in_newton_phase_single, sample_weight_jax is not None))
                (
                    W_new,
                    A_new,
                    c_new,
                    alpha_new,
                    mu_new,
                    beta_new,
                    rho_new,
                    gm_new,
                    new_sched_state,
                    single_history,
                ) = _scan_fn(
                    W,
                    A,
                    c,
                    alpha,
                    mu,
                    beta,
                    rho,
                    gm,
                    data_white,
                    log_det_sphere,
                    self.config.newt_start,
                    _as_i32_scalar(iteration),
                    self.config.invsigmin,
                    self.config.invsigmax,
                    self.config.minrho,
                    self.config.maxrho,
                    do_newton_static,
                    update_c_static,
                    do_sphere_static,
                    doscaling_static,
                    update_alpha_static,
                    update_mu_static,
                    update_beta_static,
                    update_rho_static,
                    sample_weight=sample_weight_jax,
                    compute_newton=in_newton_phase_single,
                    sched_state=sched_state,
                    n_steps=_as_i32_scalar(1),
                    block_steps=_scan_steps,
                )
                ll_h_s, is_good_h_s, newton_used_h_s, should_stop_h_s, _ran_h_s, _lrate_h_s = (
                    single_history
                )
                ll_curr = ll_h_s[0]
                is_good = is_good_h_s[0]
                newton_used = newton_used_h_s[0]
                should_stop = should_stop_h_s[0]
            else:
                step_kwargs: dict[str, Any] = {
                    "sample_weight": sample_weight_jax,
                    "sched_state": sched_state,
                }
                if _supports_newton_skip:
                    step_kwargs["compute_newton"] = bool(
                        newton_active(do_newton_static, iteration, self.config.newt_start)
                    )

                (
                    W_new,
                    A_new,
                    c_new,
                    alpha_new,
                    mu_new,
                    beta_new,
                    rho_new,
                    gm_new,
                    ll_curr,
                    is_good,
                    newton_used,
                    new_sched_state,
                    should_stop,
                ) = _step_fn(
                    W,
                    A,
                    c,
                    alpha,
                    mu,
                    beta,
                    rho,
                    gm,
                    data_white,
                    log_det_sphere,
                    # Config scalars
                    self.config.newt_start,
                    iteration,
                    self.config.invsigmin,
                    self.config.invsigmax,
                    self.config.minrho,
                    self.config.maxrho,
                    # Config flags (static)
                    do_newton_static,
                    update_c_static,
                    do_sphere_static,
                    doscaling_static,
                    update_alpha_static,
                    update_mu_static,
                    update_beta_static,
                    update_rho_static,
                    **step_kwargs,
                )

            # Always accept the guarded state (on bad step or converged early
            # exit, inputs are returned unchanged; safe for donate_argnums).
            W, A, c, alpha, mu, beta, rho, gm = (
                W_new,
                A_new,
                c_new,
                alpha_new,
                mu_new,
                beta_new,
                rho_new,
                gm_new,
            )
            sched_state = new_sched_state

            # Block until scalars are ready (synchronize for checking)
            is_good_val = bool(is_good)
            ll_val = float(ll_curr)
            newton_used_val = bool(newton_used)
            should_stop_val = bool(should_stop)

            if not is_good_val:
                if iteration % 10 == 0:
                    logger.warning(
                        "Iter %d: NaN/Inf detected, reducing lrate to %.2e",
                        iteration,
                        float(sched_state.lrate),
                    )
                iteration_times.append(time.perf_counter() - iter_start)
                elapsed_times.append(time.perf_counter() - start_time)
                iteration += 1
                continue

            LL.append(ll_val)

            if should_stop_val:
                logger.info("Converged at iteration %d (LL = %.6f)", iteration, ll_val)
                converged = True
                iteration_times.append(time.perf_counter() - iter_start)
                elapsed_times.append(time.perf_counter() - start_time)
                break

            # ========== Sample Rejection (do_reject) ==========
            # Monotone cumulative mask: each round recomputes the threshold
            # mean - rejsig*std of the per-sample TOTAL LL over the CURRENT good
            # samples and drops those below it. Rejected samples are never
            # re-accepted and are zero-weighted in the EM via `sample_weight`
            # (the data is NOT subsetted). For M>1 rejection is GLOBAL across
            # models, on the mixture LL.
            if pending_sample_lls is not None:
                if good_mask is None:
                    good_mask = np.ones(n_samples_orig, dtype=bool)
                good_mask, _n_newly = _reject_threshold(
                    pending_sample_lls, good_mask, self.config.rejsig
                )
                rej_count += 1
                sample_weight_jax = jnp.asarray(good_mask.astype(np.float64), dtype=estep_dtype)
                n_rej_total = int((~good_mask).sum())
                if iteration % 10 == 0 or rej_count == 1:
                    logger.info(
                        "Iter %d: rejection round %d — %d/%d samples rejected (%.2f%%)",
                        iteration,
                        rej_count,
                        n_rej_total,
                        n_samples_orig,
                        100.0 * n_rej_total / n_samples_orig,
                    )

            # Track Newton usage
            in_newton_phase = bool(
                newton_active(do_newton_static, iteration, self.config.newt_start)
            )
            if in_newton_phase:
                if newton_used_val:
                    newton_count += 1
                else:
                    natgrad_fallback_count += 1

            # Progress output
            if iteration % 10 == 0:
                lrate_log = float(sched_state.lrate)
                if in_newton_phase:
                    mode = "N" if newton_used_val else "ng"
                    logger.info(
                        "Iter %4d: LL = %.6f, lrate = %.2e [%s]",
                        iteration,
                        ll_val,
                        lrate_log,
                        mode,
                    )
                else:
                    logger.info("Iter %4d: LL = %.6f, lrate = %.2e", iteration, ll_val, lrate_log)

            iteration_times.append(time.perf_counter() - iter_start)
            elapsed_times.append(time.perf_counter() - start_time)

            # Checkpoint
            if (
                self.config.outdir is not None
                and self.config.writestep > 0
                and (iteration + 1) % self.config.writestep == 0
            ):
                # Need to bring back to CPU for saving
                self.result_ = AmicaResult(
                    unmixing_matrix_white_=np.asarray(W),
                    mixing_matrix_white_=np.asarray(A),
                    unmixing_matrix_sensor_=np.asarray(W @ sphere),
                    mixing_matrix_sensor_=np.asarray(desphere @ A),
                    whitener_=np.asarray(sphere),
                    dewhitener_=np.asarray(desphere),
                    mean_=np.asarray(mean),
                    alpha_=np.asarray(alpha),
                    mu_=np.asarray(mu),
                    rho_=np.asarray(rho),
                    sbeta_=np.asarray(beta),
                    c_=np.asarray(c),
                    gm_=np.asarray(gm),
                    log_likelihood=np.array(LL),
                    iteration_times=np.array(iteration_times),
                    elapsed_times=np.array(elapsed_times),
                    n_iter=len(iteration_times),
                    converged=converged,
                    data_scale=scaling_factor,
                )
                self.save(self.config.outdir)
                logger.info("Saved checkpoint to %s", self.config.outdir)

            iteration += 1

        if not converged:
            logger.info("Reached max_iter (%d)", self.config.max_iter)

        # Newton diagnostic summary
        if do_newton_static and self.config.newt_start < len(LL):
            total_newton_iters = newton_count + natgrad_fallback_count
            if total_newton_iters > 0:
                pct = 100.0 * newton_count / total_newton_iters
                logger.info(
                    "Newton: %d/%d iterations used Newton (%.0f%%), "
                    "%d fell back to natural gradient",
                    newton_count,
                    total_newton_iters,
                    pct,
                    natgrad_fallback_count,
                )

        # ========== Multi-model: model-posterior time-course p(h|t) ==========
        model_posteriors = None
        if self.config.num_models > 1:
            from .multimodel import compute_model_posteriors

            # The intermediate per-model sources here are (M, n_components, n_samples)
            # evaluated on the XLA path in state dtype, so use the XLA-pass chunk size.
            model_posteriors = np.asarray(
                compute_model_posteriors(
                    data_white,
                    W,
                    c,
                    alpha,
                    mu,
                    beta,
                    rho,
                    gm,
                    log_det_sphere,
                    chunk_size=_eff_xla_pass_chunk_size,
                )
            )

        # ========== Construct Result ==========
        W_np = np.asarray(W)
        A_np = np.asarray(A)
        sphere_np = np.asarray(sphere)
        desphere_np = np.asarray(desphere)
        self.result_ = AmicaResult(
            unmixing_matrix_white_=W_np,
            mixing_matrix_white_=A_np,
            unmixing_matrix_sensor_=np.asarray(W_np @ sphere_np),
            mixing_matrix_sensor_=np.asarray(desphere_np @ A_np),
            whitener_=sphere_np,
            dewhitener_=desphere_np,
            mean_=np.asarray(mean),
            alpha_=np.asarray(alpha),
            mu_=np.asarray(mu),
            rho_=np.asarray(rho),
            sbeta_=np.asarray(beta),
            c_=np.asarray(c),
            gm_=np.asarray(gm),
            log_likelihood=np.array(LL),
            iteration_times=np.array(iteration_times),
            elapsed_times=np.array(elapsed_times),
            n_iter=len(iteration_times),
            converged=converged,
            data_scale=scaling_factor,
            model_posteriors_=model_posteriors,
            sample_mask_=good_mask,
            n_rejected_=int((~good_mask).sum()) if good_mask is not None else 0,
        )

        assert self.result_ is not None
        return self.result_

    def _initialize_params(
        self,
        n_components: int,
        n_mix: int,
        n_models: int,
        dtype: Any = jnp.float64,
        init_weights: np.ndarray | None = None,
        init_params: dict | None = None,
    ) -> tuple[jnp.ndarray, ...]:
        """Initialize model parameters.

        Parameters
        ----------
        n_components : int
            Number of ICA components.
        n_mix : int
            Number of Gaussian mixture components.
        n_models : int
            Number of ICA models.
        dtype : Any
            JAX dtype for parameters (jnp.float32 or jnp.float64).
        init_weights : np.ndarray, optional
            Precomputed unmixing matrix (W) to use.
        init_params : dict, optional
            Dictionary containing initial values for 'alpha', 'mu', 'beta',
            'rho', and optionally 'A' (whitened mixing matrix matching
            ``init_weights`` to avoid ``pinv(W)`` round-trip error when
            resuming from a checkpoint).

        Returns
        -------
        W : jnp.ndarray, shape (n_components, n_components)
            Initial unmixing matrix.
        A : jnp.ndarray, shape (n_components, n_components)
            Initial mixing matrix (inverse of W).
        alpha : jnp.ndarray, shape (n_mix, n_components)
            Initial mixture weights.
        mu : jnp.ndarray, shape (n_mix, n_components)
            Initial mixture locations.
        beta : jnp.ndarray, shape (n_mix, n_components)
            Initial mixture inverse scales (sbeta).
        rho : jnp.ndarray, shape (n_mix, n_components)
            Initial mixture shape parameters.
        c : jnp.ndarray, shape (n_components,)
            Initial model centers.
        gm : jnp.ndarray, shape (n_models,)
            Initial model probabilities.
        """
        rng = _numpy_rng(self.random_state)

        if n_models > 1:
            # Multi-model init: per-model arrays with INDEPENDENT jitter so the
            # models start distinct (identical inits never separate under EM).
            # init_weights/init_params are not applied per-model here; use a 3D
            # warm-start path in future if needed.
            def _rand_A():
                if self.config.fix_init:
                    return np.eye(n_components, dtype=np.float64)
                A_h = np.eye(n_components, dtype=np.float64) + 0.01 * (
                    0.5 - rng.random((n_components, n_components))
                )
                cn = np.linalg.norm(A_h, axis=0)
                cn = np.where(cn > 0.0, cn, 1.0)
                return A_h / cn

            A = jnp.asarray(np.stack([_rand_A() for _ in range(n_models)]), dtype=dtype)
            W = jax.vmap(jnp.linalg.pinv)(A)

            alpha = jnp.ones((n_models, n_mix, n_components), dtype=dtype) / n_mix
            base = np.arange(n_mix, dtype=np.float64) - (n_mix - 1) / 2.0
            mu_np = (
                np.broadcast_to(base[None, :, None], (n_models, n_mix, n_components))
                .astype(np.float64)
                .copy()
            )
            if not self.config.fix_init:
                mu_np = mu_np + 0.05 * (1.0 - 2.0 * rng.random((n_models, n_mix, n_components)))
            mu = jnp.asarray(mu_np, dtype=dtype)
            if self.config.fix_init:
                beta = jnp.ones((n_models, n_mix, n_components), dtype=dtype)
            else:
                beta = jnp.asarray(
                    1.0 + 0.1 * (0.5 - rng.random((n_models, n_mix, n_components))),
                    dtype=dtype,
                )
            rho = jnp.full((n_models, n_mix, n_components), self.config.rho0, dtype=dtype)
            c = jnp.zeros((n_models, n_components), dtype=dtype)
            gm = jnp.ones(n_models, dtype=dtype) / n_models
            return W, A, alpha, mu, beta, rho, c, gm

        # Initialize mixing matrix then invert to get W.
        if init_weights is not None:
            W = jnp.asarray(init_weights, dtype=dtype)
            if init_params is not None and "A" in init_params:
                A = jnp.asarray(init_params["A"], dtype=dtype)
                if A.shape != (n_components, n_components):
                    raise ValueError(
                        f"init_params['A'] must have shape ({n_components}, {n_components}), "
                        f"got {A.shape}; pass a whitened mixing matrix matching n_components."
                    )
            else:
                A = jnp.linalg.pinv(W)
        else:
            if init_params is not None and "A" in init_params:
                raise ValueError(
                    "init_params['A'] requires init_weights to also be provided; "
                    "pass both init_weights (W) and init_params['A'] (whitened mixing matrix), "
                    "or omit 'A'."
                )
            if self.config.fix_init:
                A_np = np.eye(n_components, dtype=np.float64)
            else:
                noise = rng.random((n_components, n_components))
                A_np = 0.01 * (0.5 - noise)
                A_np += np.eye(n_components, dtype=np.float64)
                col_norms = np.linalg.norm(A_np, axis=0)
                col_norms = np.where(col_norms > 0.0, col_norms, 1.0)
                A_np = A_np / col_norms
            A = jnp.asarray(A_np, dtype=dtype)
            W = jnp.linalg.pinv(A)

        # Initialize mixture parameters
        if init_params is not None and "alpha" in init_params:
            alpha = jnp.asarray(init_params["alpha"], dtype=dtype)
        else:
            # alpha: uniform mixture weights
            alpha = jnp.ones((n_mix, n_components), dtype=dtype) / n_mix

        if init_params is not None and "mu" in init_params:
            mu = jnp.asarray(init_params["mu"], dtype=dtype)
        else:
            base = np.arange(n_mix, dtype=np.float64) - (n_mix - 1) / 2.0
            mu_np = base[:, None] * np.ones((n_mix, n_components), dtype=np.float64)
            if not self.config.fix_init:
                noise = rng.random((n_mix, n_components))
                mu_np = mu_np + 0.05 * (1.0 - 2.0 * noise)
            mu = jnp.asarray(mu_np, dtype=dtype)

        if init_params is not None and ("beta" in init_params or "sbeta" in init_params):
            beta_key = "beta" if "beta" in init_params else "sbeta"
            beta = jnp.asarray(init_params[beta_key], dtype=dtype)
        else:
            if self.config.fix_init:
                beta = jnp.ones((n_mix, n_components), dtype=dtype)
            else:
                noise = rng.random((n_mix, n_components))
                beta = jnp.asarray(1.0 + 0.1 * (0.5 - noise), dtype=dtype)

        if init_params is not None and "rho" in init_params:
            rho = jnp.asarray(init_params["rho"], dtype=dtype)
        else:
            # rho: start at middle value
            rho = jnp.full((n_mix, n_components), self.config.rho0, dtype=dtype)

        # Model center: zero
        c = jnp.zeros(n_components, dtype=dtype)

        # Model weights: uniform
        gm = jnp.ones(n_models, dtype=dtype) / n_models

        return W, A, alpha, mu, beta, rho, c, gm

    def transform(self, data: np.ndarray, model_idx: int | None = None) -> np.ndarray:
        """Apply fitted unmixing to new data.

        Parameters
        ----------
        data : np.ndarray, shape (n_channels, n_samples)
            New data to transform.
        model_idx : int, optional
            Model index to use for multi-model fits. When ``None`` (default),
            returns shape ``(n_components, n_samples)`` for single-model fits
            and ``(n_models, n_components, n_samples)`` for multi-model fits.

        Returns
        -------
        sources : np.ndarray
            Source activations, shape ``(n_components, n_samples)`` or
            ``(n_models, n_components, n_samples)``.
        """
        if self.result_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        return _compute_sources(self.result_, data, model_idx=model_idx)

    def inverse_transform(self, sources: np.ndarray, model_idx: int | None = None) -> np.ndarray:
        """Reconstruct sensor-space data from sources.

        Parameters
        ----------
        sources : np.ndarray
            Source activations, shape ``(n_components, n_samples)`` (for
            single-model fits or when ``model_idx`` is given) or
            ``(n_models, n_components, n_samples)`` (for multi-model fits when
            ``model_idx is None``).
        model_idx : int, optional
            Model index to reconstruct from for multi-model fits.

        Returns
        -------
        data : np.ndarray
            Reconstructed sensor data, shape ``(n_channels, n_samples)`` or
            ``(n_models, n_channels, n_samples)``.
        """
        if self.result_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        sources = np.asarray(sources, dtype=np.float64)
        A_sensor = np.asarray(self.result_.mixing_matrix_sensor_, dtype=np.float64)
        desphere = np.asarray(self.result_.dewhitener_, dtype=np.float64)
        mean = np.asarray(self.result_.mean_, dtype=np.float64)
        c = np.asarray(self.result_.c_, dtype=np.float64)
        data_scale = float(self.result_.data_scale)

        if A_sensor.ndim == 2:
            if model_idx is not None and model_idx != 0:
                raise IndexError(f"model_idx={model_idx} out of range for single-model result")
            offset = (desphere @ c + mean)[:, None]
            return (A_sensor @ sources + offset) / data_scale

        n_models = A_sensor.shape[0]
        if model_idx is not None:
            if not -n_models <= model_idx < n_models:
                raise IndexError(f"model_idx={model_idx} out of range for {n_models} models")
            offset = (desphere @ c[model_idx] + mean)[:, None]
            return (A_sensor[model_idx] @ sources + offset) / data_scale

        if sources.ndim != 3 or sources.shape[0] != n_models:
            raise ValueError(
                "Multi-model inverse_transform requires model_idx or sources with shape "
                f"({n_models}, n_components, n_samples); got shape {sources.shape}."
            )
        offsets = (c @ desphere.T + mean[None, :])[:, :, None]
        return (A_sensor @ sources + offsets) / data_scale

    def save(self, outdir: str | Path) -> None:
        """Save model in jamica binary directory format.

        Writes little-endian column-major float64 arrays plus a
        ``jamica_meta.json`` sidecar storing ``data_scale`` and fit metadata
        in jamica binary directory format; not readable by Fortran AMICA or
        EEGLAB tools.

        Parameters
        ----------
        outdir : str or Path
            Output directory.
        """
        if self.result_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)

        # Save in jamica binary directory format (column-major float64)
        def save_binary(name: str, arr: np.ndarray):
            np.asarray(arr, dtype="<f8").ravel(order="F").tofile(outdir / name)

        save_binary("A", self.result_.mixing_matrix_sensor_)
        save_binary("W", self.result_.unmixing_matrix_white_)
        save_binary("S", self.result_.whitener_)
        save_binary("mean", self.result_.mean_)
        save_binary("alpha", self.result_.alpha_)
        save_binary("mu", self.result_.mu_)
        save_binary("rho", self.result_.rho_)
        save_binary("sbeta", self.result_.sbeta_)
        save_binary("c", self.result_.c_)
        save_binary("gm", self.result_.gm_)
        save_binary("LL", self.result_.log_likelihood)

        meta = {
            "n_models": int(self.result_.gm_.size),
            "n_components": int(self.result_.unmixing_matrix_white_.shape[-1]),
            "n_channels": int(self.result_.whitener_.shape[1]),
            "n_mix": int(self.result_.alpha_.shape[-2]),
            "data_scale": float(self.result_.data_scale),
            "converged": bool(self.result_.converged),
            "n_iter": int(self.result_.n_iter),
        }
        (outdir / "jamica_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        logger.info("Saved model to %s", outdir)

    @classmethod
    def load(cls, outdir: str | Path) -> Amica:
        """Load model from jamica binary directory format.

        Reads checkpoints written by :meth:`Amica.save` in jamica binary
        directory format; not readable by Fortran AMICA or EEGLAB tools.
        Supports single-model and multi-model checkpoints, rectangular PCA
        reduction (``pcakeep < n_channels``), and optional ``jamica_meta.json``
        metadata (restoring ``data_scale``).

        Parameters
        ----------
        outdir : str or Path
            Input directory created by :meth:`Amica.save`.

        Returns
        -------
        model : Amica
            Loaded AMICA model.
        """
        outdir = Path(outdir)
        if not outdir.exists():
            raise FileNotFoundError(f"Directory {outdir} does not exist")

        meta_path = outdir / "jamica_meta.json"
        meta: dict[str, Any] = (
            json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        )

        # Helper to read binary double files in column-major order
        def read_bin(name: str, shape: tuple[int, ...] | None = None):
            p = outdir / name
            if not p.exists():
                return None
            data = np.fromfile(p, dtype="<f8")
            if shape is not None:
                data = data.reshape(shape, order="F")
            return data

        # Load W and infer n_models / n_components
        W_raw = read_bin("W")
        if W_raw is None:
            raise FileNotFoundError(f"Could not find W in {outdir}")

        gm_raw = read_bin("gm")
        if gm_raw is not None:
            n_models = int(gm_raw.size)
            gm = gm_raw
        else:
            n_models = int(meta.get("n_models", 1))
            gm = np.ones(n_models, dtype=np.float64) / n_models

        n_comp_sq, rem = divmod(int(W_raw.size), n_models)
        n_components = round(float(np.sqrt(n_comp_sq)))
        if rem != 0 or n_components * n_components != n_comp_sq:
            raise ValueError(f"W file size {W_raw.size} is incompatible with {n_models} models")
        W_shape: tuple[int, ...] = (
            (n_components, n_components)
            if n_models == 1
            else (n_models, n_components, n_components)
        )
        W = W_raw.reshape(W_shape, order="F")

        # Infer n_channels from present sensor-space files (handles pcakeep < n_channels)
        mean_raw = read_bin("mean")
        S_raw = read_bin("S")
        A_raw = read_bin("A")
        if mean_raw is not None:
            n_channels = int(mean_raw.size)
        elif S_raw is not None and S_raw.size % n_components == 0:
            n_channels = int(S_raw.size // n_components)
        elif A_raw is not None and A_raw.size % (n_models * n_components) == 0:
            n_channels = int(A_raw.size // (n_models * n_components))
        else:
            n_channels = n_components

        S = (
            S_raw.reshape((n_components, n_channels), order="F")
            if S_raw is not None
            else np.eye(n_components, n_channels, dtype=np.float64)
        )
        desphere = np.linalg.pinv(S)
        A_white = np.linalg.pinv(W)
        A_shape: tuple[int, ...] = (
            (n_channels, n_components) if n_models == 1 else (n_models, n_channels, n_components)
        )
        if A_raw is not None:
            A = A_raw.reshape(A_shape, order="F")
        else:
            A = desphere @ A_white if n_models == 1 else desphere[None, :, :] @ A_white

        mean = mean_raw if mean_raw is not None else np.zeros(n_channels, dtype=np.float64)

        c_shape: tuple[int, ...] = (n_components,) if n_models == 1 else (n_models, n_components)
        c = read_bin("c", c_shape)
        if c is None:
            c = np.zeros(c_shape, dtype=np.float64)

        # Check size of alpha to infer n_mix
        alpha_raw = read_bin("alpha")
        if alpha_raw is not None:
            n_mix = int(alpha_raw.size // (n_models * n_components))
            mix_shape: tuple[int, ...] = (
                (n_mix, n_components) if n_models == 1 else (n_models, n_mix, n_components)
            )
            alpha = alpha_raw.reshape(mix_shape, order="F")
            mu = read_bin("mu", mix_shape)
            if mu is None:
                mu = np.zeros(mix_shape, dtype=np.float64)
            sbeta = read_bin("sbeta", mix_shape)
            if sbeta is None:
                sbeta = np.ones(mix_shape, dtype=np.float64)
            rho = read_bin("rho", mix_shape)
            if rho is None:
                rho = np.full(mix_shape, 1.5, dtype=np.float64)
        else:
            n_mix = 1
            mix_shape = (1, n_components) if n_models == 1 else (n_models, 1, n_components)
            alpha = np.ones(mix_shape, dtype=np.float64)
            mu = np.zeros(mix_shape, dtype=np.float64)
            sbeta = np.ones(mix_shape, dtype=np.float64)
            rho = np.full(mix_shape, 1.5, dtype=np.float64)

        LL = read_bin("LL")
        if LL is None:
            LL = np.array([])

        data_scale = float(meta.get("data_scale", 1.0))
        converged = bool(meta.get("converged", True))
        n_iter = int(meta["n_iter"]) if ("n_iter" in meta and LL.size > 0) else len(LL)

        result = AmicaResult(
            unmixing_matrix_white_=W,
            mixing_matrix_white_=A_white,
            unmixing_matrix_sensor_=W @ S,
            mixing_matrix_sensor_=A,
            whitener_=S,
            dewhitener_=desphere,
            mean_=mean,
            alpha_=alpha,
            mu_=mu,
            rho_=rho,
            sbeta_=sbeta,
            c_=c,
            gm_=gm,
            log_likelihood=LL,
            n_iter=n_iter,
            converged=converged,
            data_scale=data_scale,
        )

        # Reconstruct the Amica object
        config = AmicaConfig(num_models=n_models, num_mix_comps=n_mix)
        model = cls(config=config)
        model.result_ = result
        return model


def _compute_sources(result: Any, data: np.ndarray, model_idx: int | None = None) -> np.ndarray:
    """Project sensor data to source activations using a fitted AMICA result.

    Applies ``data_scale``, mean removal, whitening, optional model center
    ``c_``, and unmixing ``W``. Returns shape ``(n_components, n_samples)`` for
    single-model results or when ``model_idx`` is specified, and
    ``(n_models, n_components, n_samples)`` for multi-model results when
    ``model_idx is None``.
    """
    data_scale = float(getattr(result, "data_scale", 1.0))
    data_scaled = np.asarray(data, dtype=np.float64) * data_scale
    centered = data_scaled - np.asarray(result.mean_, dtype=np.float64)[:, None]
    whitened = np.asarray(result.whitener_, dtype=np.float64) @ centered
    W = np.asarray(result.unmixing_matrix_white_, dtype=np.float64)
    c_raw = getattr(result, "c_", None)
    c = None if c_raw is None else np.asarray(c_raw, dtype=np.float64)

    if W.ndim == 2:
        if model_idx is not None and model_idx != 0:
            raise IndexError(f"model_idx={model_idx} out of range for single-model result")
        w_centered = whitened if c is None else whitened - c[:, None]
        return W @ w_centered

    n_models = W.shape[0]
    if model_idx is not None:
        if not -n_models <= model_idx < n_models:
            raise IndexError(f"model_idx={model_idx} out of range for {n_models} models")
        w_centered = whitened if c is None else whitened - c[model_idx][:, None]
        return W[model_idx] @ w_centered

    if c is None:
        return W @ whitened
    return W @ (whitened[None, :, :] - c[:, :, None])


def amica(
    X,
    n_components=None,
    whiten=False,
    return_n_iter=False,
    random_state=None,
    max_iter=2000,
    num_mix=3,
    *,
    num_models=1,
    min_dll=1e-9,
    do_newton=True,
    newt_start=50,
    chunk_size="auto",
):
    """Fit a single AMICA model through a Picard-compatible interface.

    Returns the ``(K, W, Y)`` tuple MNE-Python's ICA dispatch expects (the
    calling convention shared by its FastICA/Infomax/Picard methods).

    With ``whiten=False``, this function is a strict preprocessed-data
    boundary: JAMICA performs no centering, sphering, or PCA, and always fits
    exactly one model. In that mode the returned unmixing matrix operates
    directly on ``X``, including when the solver applies its emergency scalar
    rescaling for numerical stability.

    Parameters
    ----------
    X : ndarray, shape (n_features, n_samples)
        Pre-whitened data, features x samples.  This matches MNE's
        ICA-method convention; MNE passes ``data[:, sel].T`` which gives
        (n_components, n_samples).
    n_components : int | None
        Number of components. With ``whiten=False``, this must be ``None`` or
        equal to ``X.shape[0]`` because the input has already been reduced by
        the caller. With ``whiten=True``, it controls JAMICA's internal PCA.
    whiten : bool
        If True, whiten the data internally. MNE always passes False
        (data is pre-whitened by MNE's PCA step).
    return_n_iter : bool
        If True, return n_iter as a fourth element: ``K, W, Y, n_iter``.
    random_state : int | numpy.random.RandomState | numpy.random.Generator | None
        Random state controlling initialization. Integer seeds are repeatable
        across calls; NumPy RNG objects are consumed in place.
    max_iter : int
        Maximum number of EM iterations.
    num_mix : int
        Number of generalized Gaussian mixture components per source.
    num_models : int
        Number of AMICA models. Only ``1`` is supported by this functional
        interface. Use :class:`jamica.AmicaICA` for multiple models.
    min_dll : float
        Minimum log-likelihood improvement used for convergence.
    do_newton : bool
        Whether to use Newton updates after the natural-gradient warm-up.
    newt_start : int
        Iteration at which Newton updates may begin.
    chunk_size : int | 'auto' | None
        Number of samples per E-step block. ``'auto'`` selects a block size
        from the active backend and available memory.

    Returns
    -------
    K : ndarray, shape (n_components, n_features), or None
        Pre-whitening matrix. Always None when ``whiten=False``, which is the
        case for MNE (it pre-whitens itself and discards this value).  When
        ``whiten=True`` this is the sphering matrix, including any scalar input
        rescaling applied by the solver.
    W : ndarray, shape (n_components, n_components)
        Unmixing matrix. With ``whiten=False``, it operates directly on ``X``.
        With ``whiten=True``, it operates on the centered data transformed by
        ``K``.
    Y : ndarray, shape (n_components, n_samples)
        Source matrix. This is exactly ``W @ X`` when ``whiten=False``;
        otherwise JAMICA's centering and the returned ``K`` are also applied.
    n_iter : int
        Number of iterations. Only returned when ``return_n_iter=True``,
        as the fourth element.
    """
    if (
        isinstance(num_models, bool)
        or not isinstance(num_models, (int, np.integer))
        or num_models != 1
    ):
        raise ValueError(
            "jamica.amica() supports a single AMICA model. "
            "For multi-model AMICA, use jamica.AmicaICA."
        )

    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must be a 2D array, got shape {X.shape}")
    if np.iscomplexobj(X) or not np.issubdtype(X.dtype, np.number):
        raise TypeError("X must contain real numeric values")
    X = np.asarray(X, dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError("X contains non-finite values (NaN or Inf)")

    n_features, n_samples = X.shape
    if n_features < 2:
        raise ValueError("X must contain at least 2 features for ICA")
    if n_samples < n_features:
        raise ValueError(
            "X must contain at least as many samples as features, got "
            f"{n_samples} samples and {n_features} features"
        )
    if n_components is not None:
        if isinstance(n_components, bool) or not isinstance(n_components, (int, np.integer)):
            raise TypeError("n_components must be an int or None")
        if not 2 <= n_components <= min(n_features, n_samples):
            raise ValueError(
                f"n_components must be between 2 and min(n_features, n_samples), got {n_components}"
            )
    if not whiten and n_components not in (None, n_features):
        raise ValueError(
            "n_components must equal X.shape[0] when whiten=False because X "
            "must already be PCA-reduced"
        )

    cfg_kwargs = {
        "max_iter": max_iter,
        "num_mix_comps": num_mix,
        "num_models": 1,
        "dtype": "float64",
        "do_sphere": whiten,
        "do_mean": whiten,
        "pcakeep": n_components if whiten else None,
        "update_c": whiten,
        "min_dll": min_dll,
        "do_newton": do_newton,
        "newt_start": newt_start,
        "chunk_size": chunk_size,
    }
    config = AmicaConfig(**cfg_kwargs)

    # X is (n_features, n_samples) — same shape the AMICA solver expects.
    solver = Amica(config, random_state=random_state)
    result = solver.fit(X)

    W_internal = np.asarray(result.unmixing_matrix_white_, dtype=np.float64)
    if whiten and n_components is None:
        # Internal PCA may reduce rank according to ``mineig``.
        expected_components = W_internal.shape[0]
    else:
        expected_components = n_features if n_components is None else n_components
    expected_shape = (expected_components, expected_components)
    if W_internal.shape != expected_shape:
        raise RuntimeError(
            "JAMICA returned an invalid single-model unmixing shape: expected "
            f"{expected_shape}, got {W_internal.shape}"
        )
    if not np.isfinite(W_internal).all():
        raise RuntimeError("JAMICA returned a non-finite unmixing matrix")
    if np.linalg.matrix_rank(W_internal) != expected_components:
        raise RuntimeError("JAMICA returned a singular unmixing matrix")

    data_scale = float(result.data_scale)
    if not np.isfinite(data_scale) or data_scale <= 0:
        raise RuntimeError(f"JAMICA returned an invalid data scale: {data_scale!r}")

    if whiten:
        # Amica.fit() computes its mean and sphere after multiplying X by
        # data_scale. Fold that scalar into K and express the mean back in the
        # caller's coordinates so K acts on the original X.
        W = W_internal
        K = data_scale * np.asarray(result.whitener_, dtype=np.float64)
        mean = np.asarray(result.mean_, dtype=np.float64).reshape(-1, 1) / data_scale
        Y = W @ (K @ (X - mean))
    else:
        # With no affine preprocessing, the solver optimized W_internal on
        # data_scale * X. Return the equivalent operator on the caller's X.
        K = None
        W = data_scale * W_internal
        Y = W @ X

    if not result.converged:
        warnings.warn(
            f"JAMICA did not converge after {result.n_iter} iteration(s). "
            "Consider increasing max_iter.",
            JamicaConvergenceWarning,
            stacklevel=2,
        )

    if return_n_iter:
        return K, W, Y, result.n_iter
    return K, W, Y
