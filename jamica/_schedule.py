"""Shared iteration schedule, learning-rate adaptation, and stopping rules.

This private module centralizes the AMICA EM learning-rate schedule and
stopping logic used by both single-model and multi-model steps on the JAX and
NumPy backends.

Schedule parameters (``newt_start``, ``rejstart``) are 1-based iteration counts
(``step = iteration + 1`` for a 0-based loop index ``iteration``). On each
iteration:

* Log-likelihood ``ll`` and normalized gradient norm ``grad_norm`` are
  evaluated before applying the parameter update.
* A likelihood decrease decays ``lrate`` and ``rholrate`` on the same
  iteration and increments a cumulative decrease counter ``numdecs`` (which is
  not cleared on increases and resets to zero upon entering the Newton phase at
  ``step == newt_start``).
* When ``numdecs`` reaches ``max_decs``, the ceiling rates (``lrate0``, and
  ``rholrate0`` / ``newtrate`` once past ``newt_start``) are decayed.
* Stopping criteria (``minlrate`` or ``min_grad_norm`` on decrease,
  ``use_min_dll`` on consecutive ``dll < min_dll`` steps, and ``use_grad_norm``)
  are evaluated before the M-step.
* The mixing-matrix learning rate ramps toward ``newtrate`` only when Newton is
  active and the Hessian is positive definite; otherwise it is capped at
  ``lrate0`` so natural-gradient fallback steps stay bounded.
"""

from __future__ import annotations

from typing import NamedTuple

from .backend import jnp


class ScheduleConfig(NamedTuple):
    """Static hyperparameters controlling learning-rate adaptation and stopping."""

    minlrate: float
    lratefact: float
    rholratefact: float
    max_decs: int
    max_incs: int
    min_dll: float
    use_min_dll: bool
    min_grad_norm: float
    use_grad_norm: bool
    do_newton: bool
    newt_start: int
    newt_ramp: int


class ScheduleState(NamedTuple):
    """Mutable per-iteration schedule state (JAX PyTree compatible)."""

    lrate: jnp.ndarray
    lrate0: jnp.ndarray
    newtrate: jnp.ndarray
    rholrate: jnp.ndarray
    rholrate0: jnp.ndarray
    numdecs: jnp.ndarray
    numincs: jnp.ndarray
    ll_prev: jnp.ndarray


def keep_old_unless(pred, new: tuple, old: tuple) -> tuple:
    """Return element-wise ``jnp.where(pred, n, o)`` across parallel tuples."""
    return tuple(jnp.where(pred, n, o) for n, o in zip(new, old, strict=True))


def newton_active(
    do_newton: bool, iteration: int | jnp.ndarray, newt_start: int | jnp.ndarray
) -> bool | jnp.ndarray:
    """Return whether Newton updates are active at 0-based ``iteration``."""
    if not do_newton:
        return False
    return (iteration + 1) >= newt_start


def rejection_due(
    do_reject: bool,
    iteration: int,
    rejstart: int,
    rejint: int,
    rej_count: int,
    numrej: int,
) -> bool:
    """Return whether a likelihood-based sample rejection pass runs at ``iteration``.

    Uses 1-based iteration count ``step = iteration + 1``: fires at
    ``step == rejstart`` and then every ``rejint`` iterations up to ``numrej``
    passes total.
    """
    if not do_reject or numrej <= 0 or rej_count >= numrej:
        return False
    step = int(iteration) + 1
    return step >= rejstart and (step - rejstart) % rejint == 0


def compute_grad_norm(dAk: jnp.ndarray) -> jnp.ndarray:
    """Compute root-mean-square norm of the mixing-matrix update direction ``dAk``.

    For single-model ``(n_comp, n_comp)`` and unshared multi-model
    ``(n_models, n_comp, n_comp)`` updates this equals
    ``sqrt(sum(dAk**2) / dAk.size)``.
    """
    return jnp.sqrt(jnp.mean(dAk * dAk))


def make_schedule_config(config) -> ScheduleConfig:
    """Build a static :class:`ScheduleConfig` from an :class:`AmicaConfig`."""
    return ScheduleConfig(
        minlrate=float(config.minlrate),
        lratefact=float(config.lratefact),
        rholratefact=float(config.rholratefact),
        max_decs=int(config.max_decs),
        max_incs=int(config.max_incs),
        min_dll=float(config.min_dll),
        use_min_dll=bool(config.use_min_dll),
        min_grad_norm=float(config.min_grad_norm),
        use_grad_norm=bool(config.use_grad_norm),
        do_newton=bool(config.do_newton),
        newt_start=int(config.newt_start),
        newt_ramp=max(1, int(config.newt_ramp)),
    )


def make_initial_schedule_state(config, dtype=jnp.float64) -> ScheduleState:
    """Initialize :class:`ScheduleState` at the start of ``Amica.fit``."""
    return ScheduleState(
        lrate=jnp.asarray(config.lrate, dtype=dtype),
        lrate0=jnp.asarray(config.lrate, dtype=dtype),
        newtrate=jnp.asarray(config.newtrate, dtype=dtype),
        rholrate=jnp.asarray(config.rholrate, dtype=dtype),
        rholrate0=jnp.asarray(config.rholrate, dtype=dtype),
        numdecs=jnp.asarray(0, dtype=jnp.int32),
        numincs=jnp.asarray(0, dtype=jnp.int32),
        ll_prev=jnp.asarray(-jnp.inf, dtype=dtype),
    )


def advance_schedule(
    state: ScheduleState,
    cfg: ScheduleConfig,
    ll: jnp.ndarray,
    grad_norm: jnp.ndarray,
    newton_used: jnp.ndarray,
    iteration: int | jnp.ndarray,
) -> tuple[ScheduleState, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Advance learning-rate schedule and evaluate stopping criteria pre-M-step.

    Uses branchless array operations on dynamic values and plain Python branches
    on static :class:`ScheduleConfig` flags so it traces cleanly under
    ``@jax.jit`` and executes identically under the NumPy fallback.

    Returns
    -------
    new_state : ScheduleState
        Updated schedule state (with ``ll_prev = ll``).
    lrate_step : jnp.ndarray
        Scalar learning rate to apply to ``A_new = A - lrate_step * dAk``.
    rholrate_step : jnp.ndarray
        Scalar learning rate to apply to ``rho`` updates on this iteration.
    should_stop : jnp.ndarray
        Scalar bool indicating convergence before applying the M-step.
    """
    dtype = state.lrate.dtype
    step = iteration + 1
    has_prev = step > 1
    ll_cast = jnp.asarray(ll, dtype=dtype)
    grad_cast = jnp.asarray(grad_norm, dtype=dtype)
    dll = ll_cast - state.ll_prev
    ll_finite = jnp.isfinite(ll_cast)
    ll_dec = has_prev & ll_finite & (ll_cast < state.ll_prev)
    grad_small = grad_cast <= cfg.min_grad_norm

    # Stop check on likelihood decrease (regardless of use_grad_norm)
    stop_lrate = ll_dec & ((state.lrate <= cfg.minlrate) | grad_small)

    # Decay on likelihood decrease when not stopping
    do_dec = ll_dec & (~stop_lrate)
    lrate = jnp.where(do_dec, state.lrate * cfg.lratefact, state.lrate)
    rholrate = jnp.where(do_dec, state.rholrate * cfg.rholratefact, state.rholrate)

    numdecs_inc = state.numdecs + 1
    hit_max_decs = do_dec & (numdecs_inc >= cfg.max_decs)
    past_newt = step > cfg.newt_start

    lrate0 = jnp.where(hit_max_decs, state.lrate0 * cfg.lratefact, state.lrate0)
    rholrate0 = jnp.where(
        hit_max_decs & past_newt,
        state.rholrate0 * cfg.rholratefact,
        state.rholrate0,
    )
    if cfg.do_newton:
        newtrate = jnp.where(
            hit_max_decs & past_newt, state.newtrate * cfg.lratefact, state.newtrate
        )
    else:
        newtrate = state.newtrate

    zero_i32 = jnp.asarray(0, dtype=state.numdecs.dtype)
    numdecs = jnp.where(do_dec, jnp.where(hit_max_decs, zero_i32, numdecs_inc), state.numdecs)

    # Small-change stopping: any dll < min_dll (including tiny negative swings
    # from floating-point rounding at convergence) increments numincs.
    if cfg.use_min_dll:
        small_inc = has_prev & ll_finite & (dll < cfg.min_dll)
        numincs = jnp.where(small_inc, state.numincs + 1, zero_i32)
        stop_dll = has_prev & (numincs > cfg.max_incs)
    else:
        numincs = state.numincs
        stop_dll = jnp.asarray(False)

    # Gradient-norm stopping
    stop_nd = (has_prev & ll_finite & grad_small) if cfg.use_grad_norm else jnp.asarray(False)

    should_stop = stop_lrate | stop_dll | stop_nd

    # Reset cumulative decrease counter upon entering the Newton phase
    if cfg.do_newton:
        numdecs = jnp.where(step == cfg.newt_start, zero_i32, numdecs)

    # Compute step learning rate (cap at lrate0 whenever Newton falls back)
    if cfg.do_newton:
        use_newt_ceiling = jnp.asarray(newton_used) & (step >= cfg.newt_start)
        ceiling = jnp.where(use_newt_ceiling, newtrate, lrate0)
    else:
        ceiling = lrate0
    ramp_inc = jnp.minimum(jnp.asarray(1.0 / cfg.newt_ramp, dtype=dtype), lrate)
    lrate_step = jnp.minimum(ceiling, lrate + ramp_inc)

    new_state = ScheduleState(
        lrate=jnp.where(should_stop, lrate, lrate_step),
        lrate0=lrate0,
        newtrate=newtrate,
        rholrate=rholrate,
        rholrate0=rholrate0,
        numdecs=numdecs,
        numincs=numincs,
        ll_prev=ll_cast,
    )
    return new_state, lrate_step, rholrate, should_stop


def select_schedule(
    is_good: jnp.ndarray,
    new_state: ScheduleState,
    old_state: ScheduleState,
) -> ScheduleState:
    """Return ``new_state`` when ``is_good`` else ``old_state`` with halved ``lrate``."""
    recovered = old_state._replace(lrate=old_state.lrate * 0.5)
    return ScheduleState(*keep_old_unless(is_good, new_state, recovered))
