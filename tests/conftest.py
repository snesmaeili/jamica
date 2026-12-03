"""
Shared pytest fixtures and backend-selection CLI option.

--backend=cpu   (default) Force JAX to use CPU
--backend=gpu           Force JAX to use GPU (skip if unavailable)
--backend=numpy         Bypass JAX entirely, use NumPy fallback

Markers:
  gpu   - skip unless --backend=gpu and a JAX GPU device is reachable
  slow  - skip unless --run-slow is passed
"""

from __future__ import annotations

import os

import numpy as np
import pytest

# ── CLI options ───────────────────────────────────────────────────────────────


def pytest_addoption(parser):
    parser.addoption(
        "--backend",
        default="cpu",
        choices=["cpu", "gpu", "numpy"],
        help="JAX backend to test against (default: cpu)",
    )
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Include slow tests (Fortran parity, long convergence)",
    )


def pytest_configure(config):
    backend = config.getoption("--backend", default="cpu")
    # Must be set before any jax import.
    if backend == "gpu":
        os.environ["JAX_PLATFORM_NAME"] = "gpu"
        os.environ.pop("JAMICA_NO_JAX", None)
    elif backend == "cpu":
        os.environ["JAX_PLATFORM_NAME"] = "cpu"
        os.environ.pop("JAMICA_NO_JAX", None)
    else:  # numpy
        os.environ["JAMICA_NO_JAX"] = "1"

    config.addinivalue_line("markers", "gpu: requires --backend=gpu and a reachable JAX GPU")
    config.addinivalue_line("markers", "slow: long-running test; pass --run-slow to include")


def pytest_collection_modifyitems(config, items):
    backend = config.getoption("--backend", default="cpu")
    run_slow = config.getoption("--run-slow", default=False)

    skip_gpu = pytest.mark.skip(reason="requires --backend=gpu")
    skip_slow = pytest.mark.skip(reason="slow test; pass --run-slow to include")

    for item in items:
        if "gpu" in item.keywords and backend != "gpu":
            item.add_marker(skip_gpu)
        if "slow" in item.keywords and not run_slow:
            item.add_marker(skip_slow)


# ── Session-scoped fixtures ───────────────────────────────────────────────────


@pytest.fixture(scope="session")
def rng():
    return np.random.RandomState(42)


@pytest.fixture(scope="session")
def tiny_data(rng):
    """4 channels x 200 samples — fast smoke-test data."""
    return rng.randn(4, 200).astype(np.float64)


@pytest.fixture(scope="session")
def laplacian_mix(rng):
    """4 independent Laplacian sources mixed through a random matrix."""
    n_src, n_samp = 4, 5000
    S = rng.laplace(size=(n_src, n_samp))
    A = rng.randn(n_src, n_src)
    return A @ S, A


@pytest.fixture(scope="session")
def make_mixed_sources():
    """Factory for seeded mixed sub-/super-Gaussian sources (Laplace, uniform, Student t)."""

    def _make(n_comp: int = 4, n_samples: int = 1200, seed: int = 7) -> np.ndarray:
        rng = np.random.default_rng(seed)
        S = np.zeros((n_comp, n_samples), dtype=np.float64)
        for i in range(n_comp):
            if i % 3 == 0:
                S[i] = rng.laplace(0.0, 1.0, n_samples)
            elif i % 3 == 1:
                S[i] = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), n_samples)
            else:
                S[i] = rng.standard_t(df=4, size=n_samples)
        S /= np.std(S, axis=1, keepdims=True)
        A = rng.standard_normal((n_comp, n_comp))
        A /= np.linalg.norm(A, axis=0, keepdims=True)
        return A @ S

    return _make


@pytest.fixture(scope="session")
def synthetic_raw(rng):
    """8-channel 2000-sample MNE RawArray (skips if MNE not installed)."""
    try:
        import mne
    except ImportError:
        pytest.skip("MNE-Python not installed")

    n_ch, n_samp = 8, 2000
    data = rng.randn(n_ch, n_samp) * 1e-6
    info = mne.create_info([f"EEG{i:03d}" for i in range(n_ch)], sfreq=256.0, ch_types="eeg")
    return mne.io.RawArray(data, info, verbose=False)


@pytest.fixture(scope="session")
def active_backend():
    """Return the string name of the active JAX backend (or 'numpy')."""
    try:
        import jax

        return jax.default_backend()
    except Exception:
        return "numpy"


@pytest.fixture(scope="session")
def cpu_device():
    """Return the first reachable JAX CPU device, or skip if unavailable."""
    from jamica.backend import HAS_JAX, jax

    if not HAS_JAX:
        pytest.skip("requires JAX backend")
    try:
        devs = jax.devices("cpu")
    except RuntimeError:
        devs = []
    if not devs:
        pytest.skip("requires a reachable JAX CPU device")
    return devs[0]
