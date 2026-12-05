"""NumPy-based fallback for JAX functions.

This module provides NumPy implementations when JAX is not available.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import numpy as np

# Allow forcing NumPy fallback via JAMICA_NO_JAX=1.
use_jax_env = os.environ.get("JAMICA_NO_JAX", "0") != "1"
HAS_JAX = False

# Optional GPU XLA flags (must be set before JAX/XLA initialize). Skip when
# running explicitly on CPU or when the caller opts out via JAMICA_NO_XLA_FLAGS=1,
# and never override flags the user has already set in XLA_FLAGS.
_allow_xla_flags = (
    use_jax_env
    and os.environ.get("JAMICA_NO_XLA_FLAGS", "0") != "1"
    and os.environ.get("JAX_PLATFORMS", "").strip().lower() != "cpu"
)
if _allow_xla_flags:
    _xla_flags = os.environ.get("XLA_FLAGS", "")
    if "triton_gemm" not in _xla_flags:
        _xla_flags = (_xla_flags + " --xla_gpu_triton_gemm_any=True").strip()
    if (
        os.environ.get("JAMICA_XLA_SCHED", "0") == "1"
        and "latency_hiding_scheduler" not in _xla_flags
    ):
        _xla_flags = (_xla_flags + " --xla_gpu_enable_latency_hiding_scheduler=true").strip()
    os.environ["XLA_FLAGS"] = _xla_flags

if use_jax_env:
    try:
        import jax

        # Enable 64-bit precision by default for scientific accuracy, unless the
        # caller explicitly configured JAX_ENABLE_X64 in the environment.
        if "JAX_ENABLE_X64" not in os.environ:
            jax.config.update("jax_enable_x64", True)

        # Configure persistent compilation cache unless disabled or already set.
        if os.environ.get("JAMICA_NO_CACHE", "0") != "1" and not jax.config.values.get(
            "jax_compilation_cache_dir"
        ):
            _cache_dir_env = os.environ.get("JAX_COMPILATION_CACHE_DIR")
            if _cache_dir_env:
                _cache_dir: str | None = _cache_dir_env
            else:
                _xdg_cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(
                    os.path.expanduser("~"), ".cache"
                )
                _cache_dir = os.path.join(_xdg_cache, "jamica", "jax_cache")
            try:
                assert _cache_dir is not None
                os.makedirs(_cache_dir, exist_ok=True)
            except OSError:
                _cache_dir = None
            if _cache_dir is not None:
                jax.config.update("jax_compilation_cache_dir", _cache_dir)
                jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)

        import jax.numpy as jnp

        HAS_JAX = True
    except ImportError:
        pass

if not HAS_JAX:
    # Use numpy as fallback
    jnp = np

    # Stub for jax.jit - just return the function unchanged
    class _JaxStub:
        """Dummy JAX module mirroring the subset of the JAX API used by AMICA.

        This allows the rest of the codebase to call `jax.vmap`, `jax.random`, etc.,
        without needing constant `if HAS_JAX:` checks everywhere.
        """

        @staticmethod
        def jit(func: Callable | None = None, **kwargs) -> Callable:
            """Stub for jax.jit. Returns the function uncompiled."""
            # handle @jax.jit() or @jax.jit(static_argnames=...)
            if func is None:

                def wrapper(f):
                    return f

                return wrapper
            return func

        @staticmethod
        def vmap(func: Callable, *args, **kwargs) -> Callable:
            """Vectorize using numpy - matches JAX vmap behavior for tuple returns.

            WARNING: This stub uses a pure Python loop over the first dimension.
            Unlike true `jax.vmap`, this does not actually vectorize operations
            in C/C++ and will be significantly slower for large batch dimensions.
            """
            in_axes = kwargs.get("in_axes", 0)

            def vmapped(*arrays):
                axes = (in_axes,) * len(arrays) if isinstance(in_axes, int) else in_axes

                # Find length of mapped axis
                n = 0
                for a, ax in zip(arrays, axes, strict=True):
                    if ax is not None:
                        n = a.shape[ax]
                        break

                results = []
                for i in range(n):
                    args_i = []
                    for a, ax in zip(arrays, axes, strict=True):
                        if ax is None:
                            args_i.append(a)
                        else:
                            args_i.append(np.take(a, i, axis=ax))
                    results.append(func(*args_i))

                def stack_tree(items):
                    first = items[0]
                    if isinstance(first, tuple):
                        return tuple(
                            stack_tree([item[j] for item in items]) for j in range(len(first))
                        )
                    if isinstance(first, list):
                        return [stack_tree([item[j] for item in items]) for j in range(len(first))]
                    return np.array(items)

                return stack_tree(results)

            return vmapped

        class random:
            """Stub for jax.random using numpy.random."""

            @staticmethod
            def PRNGKey(seed: int):
                """Create a numpy RandomState acting as a JAX PRNGKey."""
                return np.random.RandomState(seed)

            @staticmethod
            def split(key, num: int = 2):
                if hasattr(key, "randint"):
                    seeds = [key.randint(0, 2**31) for _ in range(num)]
                    return [np.random.RandomState(s) for s in seeds]
                return [np.random.RandomState(i) for i in range(num)]

            @staticmethod
            def normal(key, shape):
                if hasattr(key, "randn"):
                    return key.randn(*shape)
                return np.random.randn(*shape)

        class scipy:
            """Stub for jax.scipy."""

            class special:
                @staticmethod
                def logsumexp(a, axis=None):
                    """Stub for jax.scipy.special.logsumexp using scipy.special."""
                    from scipy.special import logsumexp

                    return logsumexp(a, axis=axis)

        class lax:
            @staticmethod
            def cond(pred, true_fun, false_fun, *operands):
                """Stub for jax.lax.cond.

                WARNING: Evaluates `pred` as a Python bool. In actual JAX, if `pred`
                is a traced array, calling `bool()` will force synchronization and
                defeat JIT compilation. Safe here only because this is the non-JIT fallback.
                """
                if pred:
                    return true_fun(*operands)
                return false_fun(*operands)

    jax = _JaxStub()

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


# Export
__all__ = ["HAS_JAX", "array_is_on_gpu", "jax", "jnp"]


def get_array_module():
    """Get the appropriate array module (jax.numpy or numpy).

    Returns
    -------
    module : module
        The `jnp` or `np` module depending on JAX availability.
    """
    return jnp


def ensure_numpy(x):
    """Convert array to numpy if it's a JAX array.

    Parameters
    ----------
    x : array-like
        Input array.

    Returns
    -------
    numpy_array : np.ndarray
        NumPy version of the input array.
    """
    return np.asarray(x)


def optional_jit(func: Callable) -> Callable:
    """Decorator that applies jax.jit only if JAX is available.

    Parameters
    ----------
    func : Callable
        Function to potentially JIT compile.

    Returns
    -------
    wrapped : Callable
        JIT-compiled function if JAX is available, otherwise the original function.
    """
    if HAS_JAX:
        return jax.jit(func)
    return func
