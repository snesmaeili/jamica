"""Tests for experimental CPU block-parallelism variants and GPU/NumPy guards."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from jamica import Amica, AmicaConfig
from jamica._cpu_parallel import resolve_cpu_parallel_config
from jamica.backend import HAS_JAX


def _make_laplace_data(n_comp: int = 8, n_samples: int = 10003, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    s = rng.laplace(size=(n_comp, n_samples))
    a_mix = np.eye(n_comp) + 0.15 * rng.standard_normal((n_comp, n_comp))
    return (a_mix @ s) * 1e-5


@pytest.mark.skipif(not HAS_JAX, reason="JAX CPU required")
@pytest.mark.parametrize(
    "env_vars,expected_chunk",
    [
        ({"JAMICA_CPU_PARALLEL_MODE": "vmap", "JAMICA_CPU_PARALLEL_P": "4"}, 1024),
        (
            {
                "JAMICA_CPU_PARALLEL_MODE": "vmap",
                "JAMICA_CPU_PARALLEL_P": "2",
                "JAMICA_CPU_BLOCK_SIZE": "4096",
            },
            4096,
        ),
    ],
)
def test_vmap_variants_parity(monkeypatch, env_vars, expected_chunk):
    """Variant (a) and (b) vmap match 6d17dc7 default to <= 1e-12 on iter-1 LL."""
    data = _make_laplace_data(n_comp=8, n_samples=10003)
    cfg = AmicaConfig(
        max_iter=10,
        newt_start=5,
        num_mix_comps=3,
        dtype="float64",
        use_min_dll=False,
        use_grad_norm=False,
    )
    for k in ("JAMICA_CPU_PARALLEL_MODE", "JAMICA_CPU_PARALLEL_P", "JAMICA_CPU_BLOCK_SIZE"):
        monkeypatch.delenv(k, raising=False)
    base_res = Amica(cfg, random_state=42).fit(data)

    for k, v in env_vars.items():
        monkeypatch.setenv(k, v)
    am = Amica(cfg, random_state=42)
    var_res = am.fit(data)

    assert am.effective_chunk_size_ == expected_chunk
    rel_ll1 = abs(var_res.log_likelihood[0] - base_res.log_likelihood[0]) / abs(
        base_res.log_likelihood[0]
    )
    assert rel_ll1 <= 1e-12
    assert abs(var_res.log_likelihood[-1] - base_res.log_likelihood[-1]) < 1e-10


@pytest.mark.skipif(not HAS_JAX, reason="JAX CPU required")
def test_vmap_with_sample_rejection(monkeypatch):
    """vmap path works cleanly with sample_weight rejection mask."""
    data = _make_laplace_data(n_comp=6, n_samples=9001)
    cfg = AmicaConfig(
        max_iter=6,
        newt_start=50,
        do_reject=True,
        rejstart=2,
        rejint=2,
        numrej=2,
        use_min_dll=False,
        use_grad_norm=False,
    )
    monkeypatch.delenv("JAMICA_CPU_PARALLEL_MODE", raising=False)
    base_res = Amica(cfg, random_state=42).fit(data)

    monkeypatch.setenv("JAMICA_CPU_PARALLEL_MODE", "vmap")
    monkeypatch.setenv("JAMICA_CPU_PARALLEL_P", "4")
    var_res = Amica(cfg, random_state=42).fit(data)

    rel_ll1 = abs(var_res.log_likelihood[0] - base_res.log_likelihood[0]) / abs(
        base_res.log_likelihood[0]
    )
    assert rel_ll1 <= 1e-12
    assert var_res.n_rejected_ == base_res.n_rejected_


@pytest.mark.skipif(not HAS_JAX, reason="JAX CPU required")
def test_shard_map_parity_subprocess():
    """Variant (c) shard_map matches default to <= 1e-12 on iter-1 LL with N % P != 0."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    snippet = (
        "import json, os, sys, numpy as np\n"
        f"sys.path.insert(0, {repo_root!r})\n"
        "from jamica import Amica, AmicaConfig\n"
        "rng = np.random.default_rng(7)\n"
        "s = rng.laplace(size=(8, 10003))\n"
        "a = np.eye(8) + 0.15 * rng.standard_normal((8, 8))\n"
        "x = (a @ s) * 1e-5\n"
        "cfg = AmicaConfig(max_iter=10, newt_start=5, use_min_dll=False, use_grad_norm=False)\n"
        "am = Amica(cfg, random_state=42)\n"
        "res = am.fit(x)\n"
        "print('JSON:' + json.dumps({'cs': am.effective_chunk_size_, 'll0': float(res.log_likelihood[0]), 'll_end': float(res.log_likelihood[-1])}))\n"
    )
    base_env = os.environ.copy()
    for k in ("JAMICA_CPU_PARALLEL_MODE", "JAMICA_CPU_PARALLEL_P", "JAMICA_CPU_BLOCK_SIZE", "XLA_FLAGS"):
        base_env.pop(k, None)
    base_env.update({"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"})

    r_base = subprocess.run([sys.executable, "-c", snippet], env=base_env, capture_output=True, text=True, check=True)
    d_base = json.loads([l for l in r_base.stdout.splitlines() if l.startswith("JSON:")][-1][5:])

    sh_env = base_env.copy()
    sh_env.update(
        {
            "JAMICA_CPU_PARALLEL_MODE": "shard_map",
            "JAMICA_CPU_PARALLEL_P": "4",
            "XLA_FLAGS": "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false",
        }
    )
    r_sh = subprocess.run([sys.executable, "-c", snippet], env=sh_env, capture_output=True, text=True, check=True)
    d_sh = json.loads([l for l in r_sh.stdout.splitlines() if l.startswith("JSON:")][-1][5:])

    assert d_sh["cs"] == 1024
    rel_ll1 = abs(d_sh["ll0"] - d_base["ll0"]) / abs(d_base["ll0"])
    assert rel_ll1 <= 1e-12
    assert abs(d_sh["ll_end"] - d_base["ll_end"]) < 1e-10


@pytest.mark.skipif(not HAS_JAX, reason="JAX CPU required")
def test_gpu_guard_disables_cpu_parallel_dispatch(monkeypatch):
    """GPU fits must never activate CPU vmap or shard_map even when env vars are set."""
    import jamica.solver as solver_mod

    monkeypatch.setenv("JAMICA_CPU_PARALLEL_MODE", "shard_map")
    monkeypatch.setenv("JAMICA_CPU_PARALLEL_P", "4")

    data = _make_laplace_data(n_comp=6, n_samples=5000)
    cfg = AmicaConfig(
        max_iter=2,
        newt_start=50,
        estep="fused",
        chunk_size=None,
        use_min_dll=False,
        use_grad_norm=False,
    )

    called_sharded = []

    def _forbid_shard(*args, **kwargs):
        called_sharded.append(True)
        raise AssertionError("CPU shard_map must never be called when device is GPU")

    with (
        patch.object(solver_mod, "_active_device_is_gpu", return_value=True),
        patch.object(solver_mod, "array_is_on_gpu", return_value=True),
        patch("jamica._cpu_parallel.make_cpu_shard_mesh", side_effect=_forbid_shard),
    ):
        am = Amica(cfg, random_state=42)
        res = am.fit(data)
        assert not called_sharded
        assert res.n_iter == 2


def test_numpy_backend_unchanged_subprocess():
    """NumPy fallback backend (JAMICA_NO_JAX=1) ignores CPU parallel env vars cleanly."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    snippet = (
        "import json, os, sys, numpy as np\n"
        f"sys.path.insert(0, {repo_root!r})\n"
        "from jamica import Amica, AmicaConfig\n"
        "from jamica.backend import HAS_JAX\n"
        "from jamica._cpu_parallel import resolve_cpu_parallel_config\n"
        "assert not HAS_JAX\n"
        "cfg_par = resolve_cpu_parallel_config()\n"
        "rng = np.random.default_rng(7)\n"
        "x = rng.laplace(size=(4, 2000)) * 1e-5\n"
        "res = Amica(AmicaConfig(max_iter=3, newt_start=50, use_min_dll=False, use_grad_norm=False), random_state=42).fit(x)\n"
        "print('JSON:' + json.dumps({'mode': cfg_par.mode, 'p': cfg_par.parallel_p, 'll0': float(res.log_likelihood[0]), 'll2': float(res.log_likelihood[-1])}))\n"
    )
    env_base = os.environ.copy()
    for k in ("JAMICA_CPU_PARALLEL_MODE", "JAMICA_CPU_PARALLEL_P", "JAMICA_CPU_BLOCK_SIZE"):
        env_base.pop(k, None)
    env_base["JAMICA_NO_JAX"] = "1"
    r_base = subprocess.run([sys.executable, "-c", snippet], env=env_base, capture_output=True, text=True, check=True)
    d_base = json.loads([l for l in r_base.stdout.splitlines() if l.startswith("JSON:")][-1][5:])

    for mode in ("vmap", "shard_map"):
        env_var = env_base.copy()
        env_var["JAMICA_CPU_PARALLEL_MODE"] = mode
        env_var["JAMICA_CPU_PARALLEL_P"] = "4"
        r_var = subprocess.run([sys.executable, "-c", snippet], env=env_var, capture_output=True, text=True, check=True)
        d_var = json.loads([l for l in r_var.stdout.splitlines() if l.startswith("JSON:")][-1][5:])
        assert d_var["mode"] == "default"
        assert d_var["p"] == 1
        assert d_var["ll0"] == d_base["ll0"]
        assert d_var["ll2"] == d_base["ll2"]


def test_resolve_cpu_parallel_config_defaults(monkeypatch):
    for k in ("JAMICA_CPU_PARALLEL_MODE", "JAMICA_CPU_PARALLEL_P", "JAMICA_CPU_BLOCK_SIZE"):
        monkeypatch.delenv(k, raising=False)
    cfg = resolve_cpu_parallel_config()
    assert cfg.mode == "default"
    assert cfg.parallel_p == 1
    assert cfg.block_size_override is None


@pytest.mark.skipif(not HAS_JAX, reason="JAX CPU required")
@pytest.mark.parametrize("n_threads,expected_b", [(1, 1024), (4, 1024), (8, 1024), (16, 4096), (32, 4096)])
def test_thread_aware_cpu_target_block(monkeypatch, n_threads, expected_b):
    from jamica._cpu_parallel import resolve_cpu_target_block
    from jamica.solver import _choose_chunk_size

    for k in ("PJRT_NPROC", "NPROC", "OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK", "JAMICA_CPU_THREAD_AWARE_BLOCK"):
        monkeypatch.delenv(k, raising=False)

    # Off by default -> unchanged 4096
    monkeypatch.setenv("PJRT_NPROC", str(n_threads))
    assert resolve_cpu_target_block(4096) == 4096
    assert _choose_chunk_size(100_000, 64, 3, device="cpu", prefer_blocking=True) == 4096

    # Enabled -> 1024 when threads <= 8, else 4096
    monkeypatch.setenv("JAMICA_CPU_THREAD_AWARE_BLOCK", "1")
    assert resolve_cpu_target_block(4096) == expected_b
    assert _choose_chunk_size(100_000, 64, 3, device="cpu", prefer_blocking=True) == expected_b
