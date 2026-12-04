"""Shared vectorized Generalized Gaussian Distribution (GGD) E-step primitives.

Both the single-model accumulator (:mod:`jamica.accumulators`) and the
multi-model accumulator (:mod:`jamica.multimodel`) evaluate the same mixture of
generalized Gaussians over source activations ``y`` of shape
``(n_comp, n_samples)`` with density parameters ``(n_mix, n_comp)``.

Using a single ``(n_comp, n_mix, n_samples)`` layout keeps reductions across
the mixture axis ``n_mix`` cache-local and eliminates nested ``vmap`` dispatch
overhead on both XLA and the NumPy fallback backend.

Algebraic identities eliminate redundant transcendentals in the hot loop:

* ``tmpy = |y_scaled|^rho = exp(rho * log(safe_abs))``
* ``|y_scaled|^(rho - 1) = 1`` when ``rho == 1``, else ``tmpy / safe_abs``
  (replaces a second ``exp((rho - 1) * log_abs)`` pass)
* ``fp * y_scaled = rho * tmpy`` (used in ``beta_denom_le2`` and ``lambda_numer``)
* ``|fp| = rho * |y_scaled|^(rho - 1)`` (reused in ``mu_denom_le2`` and
  ``kappa_numer``)
* ``rho_numer = rho * sum(u * tmpy * log_abs)`` (scales outside the time sum)

When ``update_rho=False`` and ``rho`` is identically ``1.0`` (Laplacian) or
``2.0`` (Gaussian), static specialization skips ``log`` and ``exp`` for
``|y_scaled|^rho`` altogether.
"""

from __future__ import annotations

import numpy as np

from .backend import HAS_JAX, jnp

if HAS_JAX:
    from jax.scipy.special import gammaln
else:  # pragma: no cover
    from scipy.special import gammaln

VALID_RHO_MODES = ("general", "laplace", "gaussian")


def _validate_rho_mode(rho_mode: str) -> None:
    if rho_mode not in VALID_RHO_MODES:
        raise ValueError(f"Unknown rho_mode={rho_mode!r}; expected one of {VALID_RHO_MODES}")


def resolve_rho_mode(rho: np.ndarray | jnp.ndarray, update_rho: bool) -> str:
    """Select the static GGD shape specialization for a fit.

    Parameters
    ----------
    rho : array-like
        Initial shape parameters.
    update_rho : bool
        Whether ``rho`` will be updated during EM iterations.

    Returns
    -------
    rho_mode : {"general", "laplace", "gaussian"}
        ``"laplace"`` when ``rho`` is fixed at 1.0 everywhere, ``"gaussian"``
        when fixed at 2.0 everywhere, and ``"general"`` otherwise.
    """
    if update_rho:
        return "general"
    rho_arr = np.asarray(rho)
    if np.all(rho_arr == 1.0):
        return "laplace"
    if np.all(rho_arr == 2.0):
        return "gaussian"
    return "general"


def _ggd_log_coeff(
    alpha_t: jnp.ndarray,
    beta_t: jnp.ndarray,
    rho_t: jnp.ndarray,
    dtype,
) -> jnp.ndarray:
    """Compute per-(component, mixture) log normalizing weights ``(C, J, 1)``."""
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    log2 = jnp.log(jnp.asarray(2.0, dtype=dtype))
    return (
        jnp.log(jnp.maximum(alpha_t, tiny))
        + jnp.log(jnp.maximum(beta_t, tiny))
        - jnp.asarray(gammaln(one + one / rho_t), dtype=dtype)
        - log2
    )[:, :, None]


def ggd_log_coeff(
    alpha: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    dtype,
) -> jnp.ndarray:
    """Precompute per-(component, mixture) log normalizing weights ``(C, J, 1)``.

    Hoisted outside time-blocking loops so ``gammaln`` is evaluated once per EM
    iteration rather than once per chunk.
    """
    return _ggd_log_coeff(alpha.T, beta.T, rho.T, dtype)


def _ggd_scaled_and_power(
    y: jnp.ndarray,
    mu_t: jnp.ndarray,
    beta_t: jnp.ndarray,
    rho_t: jnp.ndarray,
    *,
    rho_mode: str,
    need_log_abs: bool,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute ``(y_scaled, log_abs, tmpy)`` on the ``(C, J, B)`` grid."""
    _validate_rho_mode(rho_mode)
    dtype = y.dtype
    # The floor must be representable in the working dtype: a literal 1e-300
    # underflows to 0.0 in float32, so log_abs becomes -inf and (rho - 1) * log_abs
    # is 0 * -inf = NaN at rho = 1 (and tmpy * log_abs NaNs likewise). finfo.tiny is
    # the smallest normal in the array's dtype, keeping log_abs finite in both
    # float32 and float64.
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    y_scaled = beta_t[:, :, None] * (y[:, None, :] - mu_t[:, :, None])

    if rho_mode == "laplace":
        tmpy = jnp.abs(y_scaled)
        log_abs = jnp.log(jnp.maximum(tmpy, tiny)) if need_log_abs else jnp.zeros((), dtype=dtype)
    elif rho_mode == "gaussian":
        tmpy = y_scaled * y_scaled
        log_abs = (
            jnp.log(jnp.maximum(jnp.abs(y_scaled), tiny))
            if need_log_abs
            else jnp.zeros((), dtype=dtype)
        )
    else:
        safe_abs = jnp.maximum(jnp.abs(y_scaled), tiny)
        log_abs = jnp.log(safe_abs)
        tmpy = jnp.exp(rho_t[:, :, None] * log_abs)

    return y_scaled, log_abs, tmpy


def ggd_source_loglik(
    y: jnp.ndarray,
    alpha: jnp.ndarray,
    mu: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    *,
    rho_mode: str = "general",
    log_coeff: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute per-sample source log-likelihood summed across components.

    Parameters
    ----------
    y : jnp.ndarray, shape (n_comp, n_samples)
        Source activations.
    alpha, mu, beta, rho : jnp.ndarray, shape (n_mix, n_comp)
        Generalized-Gaussian mixture parameters.
    rho_mode : {"general", "laplace", "gaussian"}, default="general"
        Static specialization for fixed ``rho``.
    log_coeff : jnp.ndarray or None, shape (n_comp, n_mix, 1)
        Optional precomputed normalizing weights from :func:`ggd_log_coeff`.

    Returns
    -------
    source_ll : jnp.ndarray, shape (n_samples,)
        Per-sample source log-likelihood summed over ``n_comp``.
    """
    dtype = y.dtype
    n_mix = alpha.shape[0]
    a_t, m_t, b_t, r_t = alpha.T, mu.T, beta.T, rho.T
    if log_coeff is None:
        log_coeff = _ggd_log_coeff(a_t, b_t, r_t, dtype)
    _, _, tmpy = _ggd_scaled_and_power(y, m_t, b_t, r_t, rho_mode=rho_mode, need_log_abs=False)
    log_w = log_coeff - tmpy
    if n_mix == 1:
        comp_ll = log_w[:, 0, :]
    else:
        shift = jnp.max(log_w, axis=1, keepdims=True)
        denom = jnp.sum(jnp.exp(log_w - shift), axis=1, keepdims=True)
        comp_ll = shift[:, 0, :] + jnp.log(denom[:, 0, :])
    return jnp.sum(comp_ll, axis=0)


def ggd_forward_terms(
    y: jnp.ndarray,
    alpha: jnp.ndarray,
    mu: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    *,
    rho_mode: str = "general",
    need_log_abs: bool = True,
    log_coeff: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-pass GGD forward terms, responsibilities, and component LL.

    Evaluates ``log`` and ``exp`` once for ``|y_scaled|^rho`` and reuses the
    shifted exponentials for both the per-component log-likelihood and the
    floored mixture responsibilities.

    Parameters
    ----------
    y : jnp.ndarray, shape (n_comp, n_samples)
        Source activations.
    alpha, mu, beta, rho : jnp.ndarray, shape (n_mix, n_comp)
        Generalized-Gaussian mixture parameters.
    rho_mode : {"general", "laplace", "gaussian"}, default="general"
        Static specialization for fixed ``rho``.
    need_log_abs : bool, default=True
        Whether ``log_abs`` is required by downstream ``rho`` accumulation.
    log_coeff : jnp.ndarray or None, shape (n_comp, n_mix, 1)
        Optional precomputed normalizing weights from :func:`ggd_log_coeff`.

    Returns
    -------
    y_scaled : jnp.ndarray, shape (n_comp, n_mix, n_samples)
        Scaled and centered source activations ``beta * (y - mu)``.
    log_abs : jnp.ndarray, shape (n_comp, n_mix, n_samples) or ()
        ``log(max(|y_scaled|, tiny))``, or a zero scalar placeholder when
        ``need_log_abs=False`` under a specialized ``rho_mode``.
    tmpy : jnp.ndarray, shape (n_comp, n_mix, n_samples)
        ``|y_scaled|^rho``.
    resp : jnp.ndarray, shape (n_comp, n_mix, n_samples)
        Normalized mixture responsibilities (with the Fortran ``+1e-15`` floor).
    source_ll : jnp.ndarray, shape (n_comp, n_samples)
        Per-component mixture log-likelihood.
    """
    dtype = y.dtype
    eps15 = jnp.asarray(1e-15, dtype=dtype)
    n_mix = alpha.shape[0]

    a_t, m_t, b_t, r_t = alpha.T, mu.T, beta.T, rho.T
    if log_coeff is None:
        log_coeff = _ggd_log_coeff(a_t, b_t, r_t, dtype)
    y_scaled, log_abs, tmpy = _ggd_scaled_and_power(
        y, m_t, b_t, r_t, rho_mode=rho_mode, need_log_abs=need_log_abs
    )

    log_w = log_coeff - tmpy
    if n_mix == 1:
        source_ll = log_w[:, 0, :]
        resp = jnp.ones_like(log_w)
    else:
        shift = jnp.max(log_w, axis=1, keepdims=True)
        shifted = jnp.exp(log_w - shift)
        denom = jnp.sum(shifted, axis=1, keepdims=True)
        source_ll = shift[:, 0, :] + jnp.log(denom[:, 0, :])
        # Fortran adds +1e-15 floor then re-normalizes (amica17.f90:1353-1358)
        # to prevent zero responsibilities from causing 0/0 downstream.
        resp = shifted / denom + eps15
        resp = resp / jnp.sum(resp, axis=1, keepdims=True)

    return y_scaled, log_abs, tmpy, resp, source_ll


def accumulate_from_ggd_terms(
    y_scaled: jnp.ndarray,
    log_abs: jnp.ndarray,
    tmpy: jnp.ndarray,
    resp: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    sample_weight: jnp.ndarray | None = None,
    *,
    rho_mode: str = "general",
    compute_rho: bool = True,
    compute_newton: bool = True,
) -> tuple[tuple[jnp.ndarray, ...], jnp.ndarray]:
    """Derive all 7 mixture sufficient statistics and score ``g`` without extra ``log``/``exp``.

    Parameters
    ----------
    y_scaled, tmpy, resp : jnp.ndarray, shape (n_comp, n_mix, n_samples)
        Outputs of :func:`ggd_forward_terms`.
    log_abs : jnp.ndarray, shape (n_comp, n_mix, n_samples) or ()
        Output of :func:`ggd_forward_terms`.
    beta, rho : jnp.ndarray, shape (n_mix, n_comp)
        Inverse scales and shape parameters.
    sample_weight : jnp.ndarray or None, shape (n_samples,)
        Optional per-sample weight (good-sample rejection mask for ``M=1``, or
        weighted model posterior ``v_h * mask`` for ``M > 1``).
    rho_mode : {"general", "laplace", "gaussian"}, default="general"
        Static specialization for fixed ``rho``.
    compute_rho : bool, default=True
        Whether to accumulate ``rho_numer``. When ``False``, returns zeros.
    compute_newton : bool, default=True
        Whether to accumulate ``kappa_numer`` and ``lambda_numer``. When
        ``False``, returns zeros for both.

    Returns
    -------
    stats7 : tuple of 7 jnp.ndarray, each shape (n_mix, n_comp)
        ``(u_sum, mu_n, mu_d_le2, beta_d_le2, rho_n, kappa_n, lambda_n)``.
    g : jnp.ndarray, shape (n_comp, n_samples)
        Weighted score function.
    """
    _validate_rho_mode(rho_mode)
    dtype = y_scaled.dtype
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    neg_one = jnp.asarray(-1.0, dtype=dtype)
    eps12 = jnp.asarray(1e-12, dtype=dtype)

    b_t, r_t = beta.T, rho.T
    b3 = b_t[:, :, None]
    u = resp if sample_weight is None else resp * sample_weight[None, None, :]
    u_sum = jnp.sum(u, axis=2).T
    zeros_jc = jnp.zeros_like(u_sum)

    # For mu_d_le2 in all branches: fp / y_scaled = |fp| / |y_scaled| >= 0
    # everywhere; clamping |y_scaled| at 1e-12 prevents a sign flip for
    # -1e-12 < y_scaled < 0.
    if rho_mode == "laplace":
        abs_y = tmpy
        sign_y = jnp.where(y_scaled >= 0.0, one, neg_one)
        ufp = u * sign_y
        g = jnp.sum(b3 * ufp, axis=1)
        mu_n = jnp.sum(ufp, axis=2).T
        mu_d_le2 = (b_t * jnp.sum(u / jnp.maximum(abs_y, eps12), axis=2)).T
        beta_d_le2 = jnp.sum(u * abs_y, axis=2).T
        if compute_newton:
            kappa_n = u_sum
            lambda_tmp = abs_y - one
            lambda_n = jnp.sum(u * lambda_tmp * lambda_tmp, axis=2).T
        else:
            kappa_n = zeros_jc
            lambda_n = zeros_jc
    elif rho_mode == "gaussian":
        abs_y = jnp.abs(y_scaled)
        ufp = (two * u) * y_scaled
        g = jnp.sum(b3 * ufp, axis=1)
        mu_n = jnp.sum(ufp, axis=2).T
        mu_d_le2 = (two * b_t * jnp.sum(u * abs_y / jnp.maximum(abs_y, eps12), axis=2)).T
        r_tmpy = two * tmpy
        beta_d_le2 = jnp.sum(u * r_tmpy, axis=2).T
        if compute_newton:
            kappa_n = two * beta_d_le2
            lambda_tmp = r_tmpy - one
            lambda_n = jnp.sum(u * lambda_tmp * lambda_tmp, axis=2).T
        else:
            kappa_n = zeros_jc
            lambda_n = zeros_jc
    else:
        r3 = r_t[:, :, None]
        abs_y = jnp.abs(y_scaled)
        safe_abs = jnp.maximum(abs_y, tiny)
        # For rho == 1, |y|^(rho - 1) = 0**0 = 1 even at y_scaled == 0.
        # Otherwise tmpy / safe_abs = |y|^rho / |y| = |y|^(rho - 1), avoiding a
        # second exp((rho - 1) * log_abs) pass (and giving fp = 0 at y == 0
        # for rho > 1).
        abs_y_rm1 = jnp.where(r3 == one, one, tmpy / safe_abs)
        abs_fp = r3 * abs_y_rm1
        sign_y = jnp.where(y_scaled >= 0.0, one, neg_one)
        fp = sign_y * abs_fp
        ufp = u * fp
        g = jnp.sum(b3 * ufp, axis=1)
        mu_n = jnp.sum(ufp, axis=2).T
        mu_d_le2 = (b_t * jnp.sum(u * abs_fp / jnp.maximum(abs_y, eps12), axis=2)).T
        r_tmpy = r3 * tmpy
        beta_d_le2 = jnp.sum(u * r_tmpy, axis=2).T
        if compute_newton:
            kappa_n = jnp.sum(u * abs_fp * abs_fp, axis=2).T
            lambda_tmp = r_tmpy - one
            lambda_n = jnp.sum(u * lambda_tmp * lambda_tmp, axis=2).T
        else:
            kappa_n = zeros_jc
            lambda_n = zeros_jc

    rho_n = (r_t * jnp.sum(u * tmpy * log_abs, axis=2)).T if compute_rho else zeros_jc

    return (u_sum, mu_n, mu_d_le2, beta_d_le2, rho_n, kappa_n, lambda_n), g


def fused_component_estep(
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
) -> tuple[tuple[jnp.ndarray, ...], jnp.ndarray, jnp.ndarray]:
    """Single-model fused GGD E-step returning ``(stats7, g, source_ll)``."""
    y_scaled, log_abs, tmpy, resp, source_ll = ggd_forward_terms(
        y, alpha, mu, beta, rho, rho_mode=rho_mode, need_log_abs=compute_rho, log_coeff=log_coeff
    )
    stats7, g = accumulate_from_ggd_terms(
        y_scaled,
        log_abs,
        tmpy,
        resp,
        beta,
        rho,
        sample_weight,
        rho_mode=rho_mode,
        compute_rho=compute_rho,
        compute_newton=compute_newton,
    )
    return stats7, g, source_ll
