"""Log-likelihood computation for AMICA using JAX/NumPy."""

from __future__ import annotations

from .backend import jax, jnp
from .pdf import compute_source_loglikelihood


@jax.jit
def compute_log_det_W(W: jnp.ndarray) -> float:
    """Compute ``log |det(W)|`` for the unmixing matrix.

    Parameters
    ----------
    W : jnp.ndarray, shape (n_components, n_components)
        Unmixing matrix.

    Returns
    -------
    log_det : float
        Log absolute determinant.
    """
    _q, r = jnp.linalg.qr(W)
    diag = jnp.diag(r)
    return jnp.sum(jnp.log(jnp.maximum(jnp.abs(diag), jnp.finfo(diag.dtype).tiny)))


@jax.jit
def compute_model_loglikelihood(
    y: jnp.ndarray,
    alpha: jnp.ndarray,
    mu: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    log_det_W: float,
    log_det_sphere: float = 0.0,
) -> jnp.ndarray:
    """Compute ``log p(x | model)`` for a single ICA model.

    ``log p(x | h) = log |det(W_h)| + log |det(S)| + sum_i log p(y_i | h)``

    where ``S`` is the sphering matrix.

    Parameters
    ----------
    y : jnp.ndarray, shape (n_components, n_samples)
        Source activations (``W @ (sphere @ (x - mean) - c)``).
    alpha : jnp.ndarray, shape (n_mix, n_components)
        Mixture weights.
    mu : jnp.ndarray, shape (n_mix, n_components)
        Location parameters.
    beta : jnp.ndarray, shape (n_mix, n_components)
        Inverse scale parameters.
    rho : jnp.ndarray, shape (n_mix, n_components)
        Shape parameters.
    log_det_W : float
        ``log |det(W)|``.
    log_det_sphere : float
        ``log |det(S)|`` for the sphering matrix. Default is 0.

    Returns
    -------
    log_lik : jnp.ndarray, shape (n_samples,)
        Log-likelihood per sample.
    """
    # Sum of log PDFs across components
    source_ll = compute_source_loglikelihood(y, alpha, mu, beta, rho)

    # Add determinant terms
    log_lik = source_ll + log_det_W + log_det_sphere

    return log_lik


@jax.jit
def compute_average_loglikelihood(
    sample_logliks: jnp.ndarray,
    n_components: int = 1,
) -> float:
    """Compute average log-likelihood per component per sample.

    Following Fortran AMICA (line 1746-1748):
    ``LL = sum(P) / (n_samples * n_components)``

    Parameters
    ----------
    sample_logliks : jnp.ndarray, shape (n_samples,)
        Log-likelihood per sample (sum across components).
    n_components : int
        Number of ICA components. Dividing by this matches Fortran normalization.

    Returns
    -------
    avg_ll : float
        Average log-likelihood per component per sample.
    """
    # Fortran divides by (n_samples * n_components); sample_logliks is already
    # summed over components, so divide the mean by n_components.
    return jnp.mean(sample_logliks) / n_components


def compute_total_loglikelihood(
    y: jnp.ndarray,
    W: jnp.ndarray,
    alpha: jnp.ndarray,
    mu: jnp.ndarray,
    beta: jnp.ndarray,
    rho: jnp.ndarray,
    log_det_sphere: float = 0.0,
) -> float:
    """Compute average log-likelihood per component per sample for a single model.

    Parameters
    ----------
    y : jnp.ndarray, shape (n_components, n_samples)
        Source activations.
    W : jnp.ndarray, shape (n_components, n_components)
        Unmixing matrix.
    alpha : jnp.ndarray, shape (n_mix, n_components)
        Mixture weights.
    mu : jnp.ndarray, shape (n_mix, n_components)
        Location parameters.
    beta : jnp.ndarray, shape (n_mix, n_components)
        Inverse scale parameters.
    rho : jnp.ndarray, shape (n_mix, n_components)
        Shape parameters.
    log_det_sphere : float
        ``log |det(S)|``.

    Returns
    -------
    avg_ll : float
        Average log-likelihood per component per sample.
    """
    n_components = y.shape[0]
    log_det_W = compute_log_det_W(W)
    sample_lls = compute_model_loglikelihood(y, alpha, mu, beta, rho, log_det_W, log_det_sphere)
    return compute_average_loglikelihood(sample_lls, n_components)
