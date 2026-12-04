"""Data preprocessing functions for AMICA using JAX/NumPy."""

from __future__ import annotations

import numpy as np

from .backend import jnp

# Chunk size for streaming mean, covariance, and sphering in NumPy.
# 32,768 samples x 128 channels x 8 bytes = 32 MiB per block, avoiding full
# (n_channels, n_samples) centered copies while keeping BLAS dgemm cache-hot.
_PREPROCESS_CHUNK_SIZE = 32_768


def compute_mean(data: jnp.ndarray | np.ndarray) -> jnp.ndarray:
    """Compute data mean across time (samples) in bounded-memory chunks.

    Parameters
    ----------
    data : array-like, shape (n_channels, n_samples)
        Input data matrix.

    Returns
    -------
    mean : jnp.ndarray, shape (n_channels,)
        Mean value per channel.
    """
    data_np = np.asarray(data, dtype=np.float64)
    n_channels, n_samples = data_np.shape
    acc = np.zeros(n_channels, dtype=np.float64)
    for start in range(0, n_samples, _PREPROCESS_CHUNK_SIZE):
        acc += data_np[:, start : start + _PREPROCESS_CHUNK_SIZE].sum(axis=1)
    return jnp.asarray(acc / n_samples, dtype=jnp.float64)


def compute_covariance(
    data: jnp.ndarray | np.ndarray,
    mean: jnp.ndarray | np.ndarray,
) -> jnp.ndarray:
    """Compute data covariance matrix in bounded-memory chunks.

    Parameters
    ----------
    data : array-like, shape (n_channels, n_samples)
        Input data matrix.
    mean : array-like, shape (n_channels,)
        Data mean per channel.

    Returns
    -------
    cov : jnp.ndarray, shape (n_channels, n_channels)
        Covariance matrix.
    """
    data_np = np.asarray(data, dtype=np.float64)
    mean_np = np.asarray(mean, dtype=np.float64)
    n_channels, n_samples = data_np.shape
    gram = np.zeros((n_channels, n_channels), dtype=np.float64)
    for start in range(0, n_samples, _PREPROCESS_CHUNK_SIZE):
        block = data_np[:, start : start + _PREPROCESS_CHUNK_SIZE] - mean_np[:, None]
        gram += block @ block.T
    return jnp.asarray(gram / n_samples, dtype=jnp.float64)


def compute_sphering_matrix(
    cov: jnp.ndarray,
    *,
    pcakeep: int | None = None,
    mineig: float = 1e-12,
    sphere_type: str = "zca",
) -> tuple[jnp.ndarray, jnp.ndarray, int]:
    """Compute whitening/sphering matrix via eigendecomposition.

    The sphering matrix S transforms data such that:
    cov(S @ data) = I

    Parameters
    ----------
    cov : jnp.ndarray, shape (n_channels, n_channels)
        Data covariance matrix.
    pcakeep : int, optional
        Number of components to keep. If None, keeps all above mineig.
    mineig : float
        Relative minimum eigenvalue threshold (scaled by the largest channel
        variance / eigenvalue, so EEG in Volts and MEG in Tesla behave
        consistently). Default is 1e-12.
    sphere_type : str
        Type of sphering: "pca" or "zca". Default is "zca".

    Returns
    -------
    sphere : jnp.ndarray, shape (n_keep, n_channels)
        Sphering/whitening matrix.
    eigenvalues : jnp.ndarray, shape (n_channels,)
        Eigenvalues of covariance (sorted descending).
    n_keep : int
        Number of components kept.
    """
    # Use scipy for more robust eigendecomposition
    import scipy.linalg as sla

    cov_np = np.asarray(cov)

    # Ensure symmetric (Fortran uses DSYEV on symmetric covariance)
    cov_np = (cov_np + cov_np.T) / 2.0

    # Guard against zero-variance channels (flat channels) using a scale-aware
    # threshold (departing from Fortran's absolute mineig comparison) so
    # low-amplitude physical units (Volt EEG, Tesla MEG) are not falsely
    # rejected while genuinely flat channels still raise.
    diag = np.diag(cov_np)
    max_diag = float(np.max(diag)) if diag.size > 0 else 0.0
    diag_tol = mineig * max_diag if max_diag > 0.0 else 0.0
    if np.any(diag <= diag_tol):
        raise ValueError(
            "Covariance matrix contains zero or near-zero variance channels. "
            "Please remove flat channels before fitting AMICA."
        )

    try:
        eigenvalues, eigenvectors = sla.eigh(cov_np)
    except np.linalg.LinAlgError:
        # Fallback to svd-based approach
        U, s, _ = sla.svd(cov_np, full_matrices=False)
        eigenvalues = s
        eigenvectors = U

    # Convert back to jnp
    eigenvalues = jnp.asarray(eigenvalues)
    eigenvectors = jnp.asarray(eigenvectors)

    # Reverse to descending order
    eigenvalues = eigenvalues[::-1]
    eigenvectors = eigenvectors[:, ::-1]

    # Ensure positive eigenvalues
    eigenvalues = jnp.maximum(eigenvalues, 0.0)

    # Determine number of components to keep using a scale-aware threshold
    max_eig = float(jnp.max(eigenvalues)) if eigenvalues.size > 0 else 0.0
    eff_mineig = mineig * max_eig if max_eig > 0.0 else mineig
    n_above_thresh = int(jnp.sum(eigenvalues > eff_mineig))

    n_keep = n_above_thresh if pcakeep is None else min(pcakeep, n_above_thresh)

    if n_keep < 1:
        raise ValueError(f"No eigenvalues above threshold {eff_mineig}. Max eigenvalue: {max_eig}")

    # Compute sphering matrix following Fortran AMICA logic.
    eigenvalues_kept = np.asarray(eigenvalues[:n_keep])
    eigenvectors_kept = np.asarray(eigenvectors[:, :n_keep])

    eig_floor = max(eff_mineig, np.finfo(np.float64).tiny)
    scaling = 1.0 / np.sqrt(np.maximum(eigenvalues_kept, eig_floor))

    # Standard PCA Sphering: S = D^(-1/2) * V^T
    S_pca = np.diag(scaling) @ eigenvectors_kept.T

    if sphere_type == "zca":
        # Symmetric/Polar Sphering
        # If n_keep < n_channels, Fortran uses an orthogonal rotation of the
        # PCA components to align them with the first n_keep sensors.
        v_block = eigenvectors_kept.T[:, :n_keep]
        u, _, vt = sla.svd(v_block, full_matrices=False)

        # Fortran equivalence: orth = vt.T @ u.T
        orth = vt.T @ u.T
        sphere_np = orth @ S_pca
    else:
        # Default PCA: S = D^(-1/2) * V^T
        sphere_np = S_pca

    sphere = jnp.asarray(sphere_np)
    return sphere, jnp.asarray(eigenvalues), n_keep


def apply_sphering(
    data: jnp.ndarray | np.ndarray,
    mean: jnp.ndarray | np.ndarray,
    sphere: jnp.ndarray | np.ndarray,
) -> jnp.ndarray:
    """Apply mean removal and sphering to data in bounded-memory chunks.

    Subtracts ``mean`` per chunk before multiplying by ``sphere`` to avoid
    catastrophic cancellation on recordings with large DC offsets while never
    allocating a full ``(n_channels, n_samples)`` centered copy.

    Parameters
    ----------
    data : array-like, shape (n_channels, n_samples)
        Input data matrix.
    mean : array-like, shape (n_channels,)
        Data mean per channel.
    sphere : array-like, shape (n_components, n_channels)
        Sphering matrix.

    Returns
    -------
    data_white : jnp.ndarray, shape (n_components, n_samples)
        Whitened data.
    """
    data_np = np.asarray(data, dtype=np.float64)
    mean_np = np.asarray(mean, dtype=np.float64)
    sphere_np = np.asarray(sphere, dtype=np.float64)
    n_components = sphere_np.shape[0]
    n_samples = data_np.shape[1]
    out = np.empty((n_components, n_samples), dtype=np.float64)
    for start in range(0, n_samples, _PREPROCESS_CHUNK_SIZE):
        stop = min(start + _PREPROCESS_CHUNK_SIZE, n_samples)
        block = data_np[:, start:stop] - mean_np[:, None]
        out[:, start:stop] = sphere_np @ block
    return jnp.asarray(out, dtype=jnp.float64)


def compute_dewhitening_matrix(
    sphere: jnp.ndarray,
    eigenvalues: jnp.ndarray,
    n_keep: int,
) -> jnp.ndarray:
    """Compute dewhitening matrix (pseudo-inverse of sphere).

    Parameters
    ----------
    sphere : jnp.ndarray, shape (n_keep, n_channels)
        Sphering matrix.
    eigenvalues : jnp.ndarray, shape (n_channels,)
        Eigenvalues from sphering computation.
    n_keep : int
        Number of components kept.

    Returns
    -------
    desphere : jnp.ndarray, shape (n_channels, n_keep)
        Dewhitening matrix (pseudo-inverse of sphere).
    """
    return jnp.linalg.pinv(sphere, rcond=1e-12)


def preprocess_data(
    data: np.ndarray,
    *,
    do_mean: bool = True,
    do_sphere: bool = True,
    pcakeep: int | None = None,
    mineig: float = 1e-12,
    sphere_type: str = "pca",
    init_mean: np.ndarray | None = None,
    init_sphere: np.ndarray | None = None,
    apply_transform: bool = True,
) -> tuple[jnp.ndarray | None, jnp.ndarray, jnp.ndarray, jnp.ndarray, int, jnp.ndarray]:
    """Full preprocessing pipeline for AMICA.

    Performs mean removal and sphering (whitening/PCA/ZCA) on input data.

    Parameters
    ----------
    data : np.ndarray, shape (n_channels, n_samples)
        Input data matrix.
    do_mean : bool
        Whether to remove the channel-wise mean.
    do_sphere : bool
        Whether to compute and apply the sphering matrix.
    pcakeep : int or None
        Number of PCA components to keep. If None, uses all components above mineig.
    mineig : float
        Relative minimum eigenvalue threshold for PCA.
    sphere_type : str
        Type of sphering: "pca" or "zca".
    init_mean : np.ndarray or None
        Pre-computed mean vector. If provided, overrides do_mean logic.
    init_sphere : np.ndarray or None
        Pre-computed sphering matrix. If provided, overrides do_sphere logic.

    Returns
    -------
    data_white : jnp.ndarray, shape (n_components, n_samples)
        Preprocessed and whitened data.
    mean : jnp.ndarray, shape (n_channels,)
        Removed mean vector.
    sphere : jnp.ndarray, shape (n_components, n_channels)
        Sphering matrix.
    desphere : jnp.ndarray, shape (n_channels, n_components)
        Dewhitening matrix.
    n_components : int
        Number of components retained.
    eigenvalues_kept : jnp.ndarray, shape (n_components,)
        Eigenvalues corresponding to the retained components.
    """

    # Keep raw sensor data in host NumPy during chunked preprocessing so we do
    # not copy (n_channels, n_samples) to JAX/GPU before optional PCA reduction.
    data_np = np.asarray(data, dtype=np.float64)
    n_channels, _n_samples = data_np.shape

    # Compute mean
    if init_mean is not None:
        mean = jnp.asarray(init_mean, dtype=jnp.float64)
    elif do_mean:
        mean = compute_mean(data_np)
    else:
        mean = jnp.zeros(n_channels, dtype=jnp.float64)

    # Compute sphering
    if init_sphere is not None:
        sphere = jnp.asarray(init_sphere, dtype=jnp.float64)
        n_components = sphere.shape[0]

        # When using injected sphere, we still compute eigenvalues from covariance
        # to support log-likelihood calculation, ensuring compatibility.
        if do_sphere:
            cov = compute_covariance(data_np, mean)
            _, eigenvalues, _ = compute_sphering_matrix(
                cov, pcakeep=pcakeep, mineig=mineig, sphere_type=sphere_type
            )
            eigenvalues_kept = eigenvalues[:n_components]
        else:
            eigenvalues_kept = jnp.ones(n_components, dtype=jnp.float64)

        desphere = compute_dewhitening_matrix(sphere, eigenvalues_kept, n_components)

    elif do_sphere:
        cov = compute_covariance(data_np, mean)
        sphere, eigenvalues, n_components = compute_sphering_matrix(
            cov, pcakeep=pcakeep, mineig=mineig, sphere_type=sphere_type
        )

        desphere = compute_dewhitening_matrix(sphere, eigenvalues, n_components)
        eigenvalues_kept = eigenvalues[:n_components]
    else:
        n_components = min(pcakeep, n_channels) if pcakeep is not None else n_channels
        sphere = jnp.eye(n_components, n_channels, dtype=jnp.float64)
        desphere = jnp.eye(n_channels, n_components, dtype=jnp.float64)
        eigenvalues_kept = jnp.ones(n_components, dtype=jnp.float64)

    # Apply preprocessing (callers sharding directly across host CPU devices
    # may set apply_transform=False to avoid materializing an unsharded copy).
    data_white = apply_sphering(data_np, mean, sphere) if apply_transform else None

    return data_white, mean, sphere, desphere, n_components, eigenvalues_kept
