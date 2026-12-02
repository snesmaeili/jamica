"""Shared helpers for constructing MNE-Python ``ICA`` objects from AMICA fits."""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np


def fold_center_into_pca_mean(
    pca_mean: np.ndarray,
    pca_components: np.ndarray,
    comp_stds: np.ndarray,
    c_h: np.ndarray | None,
    n_comp: int,
) -> np.ndarray:
    """Express an AMICA model centre as an offset to MNE's ``pca_mean_``.

    AMICA's sources for model ``h`` are ``W_h @ (x_white - c_h)``, where
    ``x_white`` is what the fit was given: the PCA projection scaled to unit
    variance per component. MNE instead computes
    ``unmixing_matrix_ @ pca_components_[:n] @ (x_prewhitened - pca_mean_)``.

    Writing ``P`` for ``pca_components[:n_comp]`` and ``D`` for
    ``diag(comp_stds)``, matching the two expressions requires
    ``D^-1 P delta = c_h``, i.e. ``P delta = D c_h``. ``P`` has orthonormal
    rows, so ``delta = P.T @ (comp_stds * c_h)``.

    Returns
    -------
    np.ndarray, shape (n_channels,)
        The per-model ``pca_mean_``. Equals ``pca_mean`` when ``c_h`` is zero
        or ``None``.
    """
    base = np.array(pca_mean, dtype=np.float64, copy=True)
    if c_h is None:
        return base
    c_arr = np.asarray(c_h, dtype=np.float64).ravel()[:n_comp]
    if not np.any(c_arr):
        return base
    scaled = np.asarray(comp_stds, dtype=np.float64).ravel()[:n_comp] * c_arr
    return base + np.asarray(pca_components[:n_comp], dtype=np.float64).T @ scaled


def build_mne_ica(
    *,
    info: Any,
    ch_names: list[str],
    pre_whitener: np.ndarray,
    pca_components: np.ndarray,
    pca_mean: np.ndarray,
    pca_explained_variance: np.ndarray,
    unmixing_matrix: np.ndarray,
    n_components: int,
    max_iter: int = 2000,
    n_iter: int = 0,
    n_samples: int = 0,
    current_fit: str = "raw",
    reject: dict[str, float] | None = None,
    amica_result: Any = None,
    model_index: int = 0,
    comp_stds: np.ndarray | None = None,
    base_pca_mean: np.ndarray | None = None,
) -> Any:
    """Construct an ``mne.preprocessing.ICA`` from precomputed AMICA matrices.

    Shared by :func:`~jamica.fit_ica`, :func:`~jamica.get_model_ica`,
    :class:`~jamica.AmicaICA`, and :meth:`~jamica.AmicaResult.to_mne` so all
    four entry points populate MNE's attributes identically.

    Constructed by assignment rather than by calling ``ICA.fit()``: MNE's fit
    sorts components by explained variance afterwards, which would break the
    correspondence between an AMICA component and its density parameters
    (``alpha`` / ``mu`` / ``beta`` / ``rho``) in ``amica_result_``.
    """
    try:
        from mne.preprocessing import ICA
    except ImportError as err:
        raise ImportError(
            "MNE-Python is required for MNE ICA conversion. Install with: pip install mne"
        ) from err

    # MNE validates ``method`` at __init__; use a known value and override below.
    ica = ICA(n_components=n_components, method="infomax", max_iter=max_iter)

    ica.info = info.copy() if hasattr(info, "copy") else info
    ica.ch_names = list(ch_names)
    ica.pre_whitener_ = pre_whitener
    ica.pca_components_ = pca_components
    ica.pca_mean_ = np.array(pca_mean, dtype=np.float64, copy=True)
    ica.pca_explained_variance_ = pca_explained_variance

    ica.n_components_ = n_components
    ica.unmixing_matrix_ = np.array(unmixing_matrix, dtype=np.float64, copy=True)
    ica.mixing_matrix_ = np.linalg.pinv(ica.unmixing_matrix_)

    ica.n_iter_ = int(n_iter)
    ica.n_samples_ = int(n_samples)
    ica.current_fit = current_fit
    ica.method = "amica"
    ica.labels_ = {}
    ica.exclude = []
    ica.reject_ = reject
    ica.drop_inds_ = np.array([], dtype=int)
    with contextlib.suppress(Exception):
        ica._ica_names = [f"ICA{ii:03d}" for ii in range(n_components)]

    ica._amica_model_index = int(model_index)
    ica.amica_result_ = amica_result
    if comp_stds is not None:
        ica._amica_comp_stds = comp_stds
    if base_pca_mean is not None:
        ica._amica_base_pca_mean = base_pca_mean

    return ica
