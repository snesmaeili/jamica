"""Per-component metrics unique to AMICA's mixture model.

These functions extract statistics from AMICA's generalized Gaussian
mixture parameters that are not available from standard ICA methods.
"""

from __future__ import annotations

import numpy as np

from .solver import AmicaResult, _compute_sources


def _slice_model_param(arr: np.ndarray, model_idx: int) -> np.ndarray:
    """Return 2D ``(n_mix, n_comp)`` slice for single- or multi-model arrays."""
    arr = np.asarray(arr)
    if arr.ndim == 3:
        return arr[model_idx]
    if model_idx != 0:
        raise IndexError(f"model_idx={model_idx} out of range for single-model result")
    return arr


def rho_mean(result: AmicaResult, model_idx: int = 0) -> np.ndarray:
    """Mean shape parameter per component across mixture components.

    Parameters
    ----------
    result : AmicaResult
        Fitted AMICA result.
    model_idx : int
        Model index for multi-model results. Default is 0.

    Returns
    -------
    rho_mean : ndarray, shape (n_components,)
        Weighted mean of rho across mixture components.
        rho=1 is Laplacian (super-Gaussian), rho=2 is Gaussian.
    """
    alpha = _slice_model_param(result.alpha_, model_idx)
    rho = _slice_model_param(result.rho_, model_idx)
    return np.sum(alpha * rho, axis=0)


def rho_range(result: AmicaResult, model_idx: int = 0) -> np.ndarray:
    """Range of shape parameter per component across mixture components.

    Parameters
    ----------
    result : AmicaResult
        Fitted AMICA result.
    model_idx : int
        Model index for multi-model results. Default is 0.

    Returns
    -------
    rho_range : ndarray, shape (n_components,)
        max(rho) - min(rho) across mixtures for each component.
        Large range indicates multimodal source density.
    """
    rho = _slice_model_param(result.rho_, model_idx)
    return np.max(rho, axis=0) - np.min(rho, axis=0)


def mixture_entropy(result: AmicaResult, model_idx: int = 0) -> np.ndarray:
    """Entropy of mixture weights per component.

    Parameters
    ----------
    result : AmicaResult
        Fitted AMICA result.
    model_idx : int
        Model index for multi-model results. Default is 0.

    Returns
    -------
    entropy : ndarray, shape (n_components,)
        Shannon entropy of alpha (mixture weights) in nats.
        Higher entropy means more uniform mixture (more complex density).
        Zero entropy means single dominant mixture component.
    """
    alpha = _slice_model_param(result.alpha_, model_idx)
    # Clip to avoid log(0)
    alpha_safe = np.clip(alpha, 1e-15, None)
    return -np.sum(alpha_safe * np.log(alpha_safe), axis=0)


def multimodality_flag(
    result: AmicaResult, threshold: float = 0.5, model_idx: int = 0
) -> np.ndarray:
    """Flag components whose source density is likely multimodal.

    A component is flagged if its mixture entropy exceeds ``threshold``
    times the maximum possible entropy (uniform weights).

    Parameters
    ----------
    result : AmicaResult
        Fitted AMICA result.
    threshold : float
        Fraction of max entropy above which a component is flagged.
    model_idx : int
        Model index for multi-model results. Default is 0.

    Returns
    -------
    is_multimodal : ndarray, shape (n_components,), dtype=bool
        Boolean array indicating whether each component is multimodal.
    """
    alpha = _slice_model_param(result.alpha_, model_idx)
    n_mix = alpha.shape[0]
    max_entropy = np.log(n_mix)
    ent = mixture_entropy(result, model_idx=model_idx)
    return ent > threshold * max_entropy


def source_kurtosis(result: AmicaResult, data: np.ndarray, model_idx: int = 0) -> np.ndarray:
    """Excess kurtosis of each source activation.

    Parameters
    ----------
    result : AmicaResult
        Fitted AMICA result.
    data : ndarray, shape (n_channels, n_samples)
        Data in sensor space (same as was fitted).
    model_idx : int
        Model index for multi-model results. Default is 0.

    Returns
    -------
    kurtosis : ndarray, shape (n_components,)
        Excess kurtosis per component (0 for Gaussian).
    """
    from scipy.stats import kurtosis as _kurt

    sources = _compute_sources(result, data, model_idx=model_idx)
    return _kurt(sources, axis=-1, fisher=True)
