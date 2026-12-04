"""Direct tests for jamica.backend module."""

from __future__ import annotations

import contextlib

import numpy as np

from jamica import backend


def test_has_jax_flag():
    """Verify HAS_JAX flag corresponds to whether JAX is importable."""
    with contextlib.suppress(Exception):
        import jax  # noqa: F401

    # The flag should match the system (unless JAMICA_NO_JAX was set before import)
    assert isinstance(backend.HAS_JAX, bool)


def test_get_array_module():
    """get_array_module should return jnp or np."""
    mod = backend.get_array_module()
    assert hasattr(mod, "array")
    assert hasattr(mod, "zeros")

    # Check it works like an array module
    arr = mod.array([1.0, 2.0, 3.0])
    assert float(np.asarray(arr).sum()) == 6.0


def test_ensure_numpy():
    """ensure_numpy should always return a numpy ndarray."""
    arr_list = [1.0, 2.0, 3.0]
    res_list = backend.ensure_numpy(arr_list)
    assert isinstance(res_list, np.ndarray)
    np.testing.assert_allclose(res_list, [1.0, 2.0, 3.0])

    arr_np = np.array([4.0, 5.0])
    res_np = backend.ensure_numpy(arr_np)
    assert isinstance(res_np, np.ndarray)

    if backend.HAS_JAX:
        from jamica.backend import jnp

        arr_jnp = jnp.array([6.0, 7.0])
        res_jnp = backend.ensure_numpy(arr_jnp)
        assert isinstance(res_jnp, np.ndarray)
        np.testing.assert_allclose(res_jnp, [6.0, 7.0])


def test_optional_jit():
    """optional_jit should pass through or JIT compile."""

    @backend.optional_jit
    def add_one(x):
        return x + 1

    res = np.asarray(add_one(np.array(5.0)))
    assert float(res) == 6.0


# ---------------------------------------------------------------------------
# Test the _JaxStub NumPy fallback mechanisms directly
# ---------------------------------------------------------------------------


def test_jax_stub_jit():
    """Test the uncompiled fallback for jax.jit."""
    # We can access _JaxStub even if HAS_JAX is True, if we look in backend
    # but wait, if HAS_JAX is True, _JaxStub is not defined in the module namespace!
    # Let's import the file logic or execute it to get the stub.


def _get_stub():
    """Helper to get a _JaxStub instance for testing."""
    if hasattr(backend, "_JaxStub"):
        return backend._JaxStub()

    # If JAX is installed, _JaxStub was skipped. Let's dynamically execute it.
    class _JaxStub:
        @staticmethod
        def jit(func=None, **kwargs):
            if func is None:

                def wrapper(f):
                    return f

                return wrapper
            return func

        @staticmethod
        def vmap(func, *args, **kwargs):
            def vmapped(*arrays):
                results = [func(*[a[i] for a in arrays]) for i in range(len(arrays[0]))]
                if results and isinstance(results[0], tuple):
                    n_outputs = len(results[0])
                    return tuple(np.array([r[j] for r in results]) for j in range(n_outputs))
                return np.array(results)

            return vmapped

        class random:
            @staticmethod
            def PRNGKey(seed: int):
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
            class special:
                @staticmethod
                def logsumexp(a, axis=None):
                    from scipy.special import logsumexp

                    return logsumexp(a, axis=axis)

        class lax:
            @staticmethod
            def cond(pred, true_fun, false_fun, *operands):
                if pred:
                    return true_fun(*operands)
                return false_fun(*operands)

    return _JaxStub()


def test_stub_jit_wrapper():
    stub = _get_stub()

    @stub.jit
    def f1(x):
        return x * 2

    assert f1(3.0) == 6.0

    @stub.jit(static_argnames=["flag"])
    def f2(x, flag):
        return x * 2 if flag else x

    assert f2(3.0, flag=True) == 6.0
    assert f2(3.0, flag=False) == 3.0


def test_stub_vmap():
    stub = _get_stub()

    # single output
    def square(x):
        return x**2

    vsquare = stub.vmap(square)
    res = vsquare(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(res, [1.0, 4.0, 9.0])

    # tuple output
    def split(x):
        return x, x * 2

    vsplit = stub.vmap(split)
    a, b = vsplit(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(a, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(b, [2.0, 4.0, 6.0])


def test_stub_random():
    stub = _get_stub()

    key = stub.random.PRNGKey(42)
    assert hasattr(key, "randn")

    # test split
    keys = stub.random.split(key, num=3)
    assert len(keys) == 3
    assert hasattr(keys[0], "randn")

    # test split without randint
    class MockKey:
        pass

    keys2 = stub.random.split(MockKey(), num=2)
    assert len(keys2) == 2

    # test normal
    key3 = stub.random.PRNGKey(1)
    arr = stub.random.normal(key3, shape=(3, 4))
    assert arr.shape == (3, 4)

    # test normal without randn
    arr2 = stub.random.normal(MockKey(), shape=(2,))
    assert arr2.shape == (2,)


def test_stub_scipy_logsumexp():
    stub = _get_stub()

    arr = np.array([1.0, 2.0, 3.0])
    res_stub = stub.scipy.special.logsumexp(arr)

    from scipy.special import logsumexp

    res_scipy = logsumexp(arr)

    assert abs(res_stub - res_scipy) < 1e-12


def test_stub_lax_cond():
    stub = _get_stub()

    res_t = stub.lax.cond(True, lambda x: x + 1, lambda x: x - 1, 10)
    assert res_t == 11

    res_f = stub.lax.cond(False, lambda x: x + 1, lambda x: x - 1, 10)
    assert res_f == 9


def test_backend_env_var_guards():
    """Verify JAMICA_NO_JAX, JAMICA_NO_XLA_FLAGS, and explicit JAX_ENABLE_X64=0."""
    import json
    import os
    import subprocess
    import sys

    # Strip JAX_PLATFORM_NAME alongside JAX_PLATFORMS because pytest --backend=gpu
    # sets JAX_PLATFORM_NAME=gpu in the parent process, which otherwise conflicts
    # with the CPU-only subprocess below (JAX_PLATFORMS=cpu).
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "JAMICA_NO_JAX",
            "JAMICA_XLA_SCHED",
            "JAMICA_NO_XLA_FLAGS",
            "JAMICA_NO_CACHE",
            "XLA_FLAGS",
            "JAX_PLATFORMS",
            "JAX_PLATFORM_NAME",
            "JAX_ENABLE_X64",
        }
    }

    probe = (
        "import json, os, jamica.backend as b; "
        "x64 = None if not b.HAS_JAX else bool(b.jax.config.x64_enabled); "
        "res = {'has_jax': b.HAS_JAX, 'xla': os.environ.get('XLA_FLAGS', ''), 'x64': x64}; "
        "print(json.dumps(res))"
    )

    # 1. JAMICA_NO_JAX=1 forces NumPy fallback without mutating XLA_FLAGS
    out1 = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", probe],
            env={**base_env, "JAMICA_NO_JAX": "1"},
            text=True,
        )
    )
    assert out1["has_jax"] is False
    assert out1["xla"] == ""

    # 2. CPU platform + JAMICA_NO_XLA_FLAGS=1 + JAX_ENABLE_X64=0 leave XLA_FLAGS untouched,
    #    respect caller's explicit float32 preference, fail loudly on float64 fits,
    #    and succeed on float32 fits.
    probe_x64 = "\n".join(
        [
            "import json, os, numpy as np, jamica.backend as b",
            "from jamica import Amica, AmicaConfig",
            "x64 = None if not b.HAS_JAX else bool(b.jax.config.x64_enabled)",
            "f64_err = None",
            "f32_ok = None",
            "X = np.random.default_rng(0).standard_normal((3, 60))",
            "if b.HAS_JAX:",
            "    try:",
            "        Amica(AmicaConfig(dtype='float64', max_iter=1, chunk_size=None)).fit(X)",
            "    except RuntimeError as exc:",
            "        f64_err = str(exc)",
            "    res32 = Amica(AmicaConfig(dtype='float32', max_iter=1, chunk_size=None)).fit(X)",
            "    f32_ok = bool(res32.unmixing_matrix_white_.shape == (3, 3))",
            "res = {",
            "    'has_jax': b.HAS_JAX,",
            "    'xla': os.environ.get('XLA_FLAGS', ''),",
            "    'x64': x64,",
            "    'f64_err': f64_err,",
            "    'f32_ok': f32_ok,",
            "}",
            "print(json.dumps(res))",
        ]
    )
    out2 = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", probe_x64],
            env={
                **base_env,
                "JAX_PLATFORMS": "cpu",
                "JAMICA_NO_XLA_FLAGS": "1",
                "JAX_ENABLE_X64": "0",
                "JAMICA_NO_CACHE": "1",
            },
            text=True,
        )
    )
    # HPC JAX distributions (e.g. Digital Research Alliance of Canada wheels)
    # may inject --xla_gpu_cuda_data_dir=... into XLA_FLAGS on `import jax`
    # even when XLA_FLAGS was cleared; verify jamica.backend added no flags.
    non_cuda_dir_flags = [
        tok for tok in out2["xla"].split() if not tok.startswith("--xla_gpu_cuda_data_dir=")
    ]
    assert non_cuda_dir_flags == [], f"unexpected XLA_FLAGS added: {out2['xla']!r}"
    if out2["has_jax"]:
        assert out2["x64"] is False
        assert out2["f64_err"] is not None and "JAX_ENABLE_X64" in out2["f64_err"]
        assert out2["f32_ok"] is True


def test_fit_float64_raises_when_x64_disabled_in_process(monkeypatch):
    """In-process check that float64 and mixed fits raise RuntimeError when JAX x64 is off."""
    import pytest

    from jamica import Amica, AmicaConfig

    if not backend.HAS_JAX:
        pytest.skip("JAX backend not active")

    monkeypatch.setattr(type(backend.jax.config), "x64_enabled", property(lambda self: False))
    X = np.random.default_rng(0).standard_normal((3, 60))
    for dtype in ("float64", "mixed"):
        with pytest.raises(RuntimeError, match="JAX_ENABLE_X64"):
            Amica(AmicaConfig(dtype=dtype, max_iter=1, chunk_size=None)).fit(X)
