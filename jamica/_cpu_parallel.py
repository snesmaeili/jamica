"""Experimental CPU block-parallelism helpers for JAX CPU E-step evaluation.

Controlled via internal environment variables (strictly CPU + JAX only; never
active on GPU or on the NumPy fallback backend):

* ``JAMICA_CPU_PARALLEL_MODE``:
  - ``""`` / ``"default"`` (default): unmodified sequential ``fori_loop``
  - ``"vmap"``: process ``P`` blocks of size ``B`` concurrently via ``jax.vmap``
    inside each ``fori_loop`` iteration (Variant (a) when ``B = 4096 // P``,
    Variant (b) when ``B = 4096``)
  - ``"shard_map"``: shard the time axis across ``P`` JAX host CPU devices
    (requires ``--xla_force_host_platform_device_count=P``) with per-device
    sequential ``fori_loop`` over block size ``B_dev`` and a single cross-device
    ``jax.lax.psum`` on ``ChunkStats`` per EM iteration (Variant (c))
* ``JAMICA_CPU_PARALLEL_P``: integer parallelism factor ``P >= 1`` (default ``1``
  for ``vmap``; ``len(jax.devices("cpu"))`` for ``shard_map``).
* ``JAMICA_CPU_BLOCK_SIZE``: optional integer override for per-block size ``B``
  (or ``B_dev`` for ``shard_map``). When unset in memory-neutral mode, defaults
  to ``max(1, base_block // P)`` for ``vmap`` and ``max(64, base_block // P)``
  for ``shard_map`` so total in-flight samples remain ``S = P * B <= base_block``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from .backend import HAS_JAX, jax, jnp

VALID_CPU_PARALLEL_MODES = ("default", "vmap", "shard_map")


@dataclass(frozen=True)
class CpuParallelConfig:
    """Resolved CPU block-parallelism configuration."""

    mode: str = "default"
    parallel_p: int = 1
    block_size_override: int | None = None


def resolve_cpu_parallel_config() -> CpuParallelConfig:
    """Read experimental CPU parallelism settings from environment variables."""
    if not HAS_JAX:
        return CpuParallelConfig()

    raw_mode = os.environ.get("JAMICA_CPU_PARALLEL_MODE", "").strip().lower()
    if not raw_mode or raw_mode == "default":
        return CpuParallelConfig()
    if raw_mode not in VALID_CPU_PARALLEL_MODES:
        raise ValueError(
            f"Unknown JAMICA_CPU_PARALLEL_MODE={raw_mode!r}; "
            f"expected one of {VALID_CPU_PARALLEL_MODES}"
        )

    raw_p = os.environ.get("JAMICA_CPU_PARALLEL_P", "").strip()
    if raw_p:
        p = int(raw_p)
        if p < 1:
            raise ValueError(f"JAMICA_CPU_PARALLEL_P must be >= 1, got {p}")
    elif raw_mode == "shard_map":
        try:
            p = len(jax.devices("cpu"))
        except Exception:
            p = 1
    else:
        p = 1

    raw_b = os.environ.get("JAMICA_CPU_BLOCK_SIZE", "").strip()
    b_override: int | None = None
    if raw_b:
        b_override = int(raw_b)
        if b_override < 1:
            raise ValueError(f"JAMICA_CPU_BLOCK_SIZE must be >= 1, got {b_override}")

    return CpuParallelConfig(mode=raw_mode, parallel_p=p, block_size_override=b_override)


def make_cpu_shard_mesh(parallel_p: int) -> Any | None:
    """Create a 1D JAX CPU Mesh of size ``min(parallel_p, n_cpu_devices)`` or None."""
    if not HAS_JAX or parallel_p <= 1:
        return None
    try:
        cpu_devs = jax.devices("cpu")
    except Exception:
        return None
    p_eff = min(parallel_p, len(cpu_devs))
    if p_eff <= 1:
        return None
    from jax.sharding import Mesh

    return Mesh(np.array(cpu_devs[:p_eff]), axis_names=("t",))


def shard_time_array_cpu(
    arr_np: np.ndarray,
    mesh: Any,
    target_dtype: Any,
) -> tuple[Any, Any | None]:
    """Shard a 1D ``(N,)`` or 2D ``(C, N)`` NumPy array along time across ``mesh``.

    Places each contiguous shard directly on its target host CPU device without
    allocating an intermediate full single-device JAX copy. Any trailing
    ``N % P`` samples (``< P``) are returned as a small replicated array so no
    padding mask is required.
    """
    from jax.sharding import NamedSharding, PartitionSpec

    devs = list(mesh.devices.flat)
    p = len(devs)
    np_dtype = np.dtype(jnp.dtype(target_dtype))
    rep_sharding = NamedSharding(mesh, PartitionSpec())

    if arr_np.ndim == 2:
        n_comp, n_samples = arr_np.shape
        shard_len = n_samples // p
        n_sharded = shard_len * p
        time_sharding = NamedSharding(mesh, PartitionSpec(None, "t"))
        per_dev = [
            jax.device_put(
                np.ascontiguousarray(arr_np[:, i * shard_len : (i + 1) * shard_len], dtype=np_dtype),
                dev,
            )
            for i, dev in enumerate(devs)
        ]
        sharded = jax.make_array_from_single_device_arrays(
            (n_comp, n_sharded), time_sharding, per_dev
        )
        rem = (
            jax.device_put(np.ascontiguousarray(arr_np[:, n_sharded:], dtype=np_dtype), rep_sharding)
            if n_sharded < n_samples
            else None
        )
        return sharded, rem

    if arr_np.ndim == 1:
        n_samples = arr_np.shape[0]
        shard_len = n_samples // p
        n_sharded = shard_len * p
        time_sharding = NamedSharding(mesh, PartitionSpec("t"))
        per_dev = [
            jax.device_put(
                np.ascontiguousarray(arr_np[i * shard_len : (i + 1) * shard_len], dtype=np_dtype),
                dev,
            )
            for i, dev in enumerate(devs)
        ]
        sharded = jax.make_array_from_single_device_arrays((n_sharded,), time_sharding, per_dev)
        rem = (
            jax.device_put(np.ascontiguousarray(arr_np[n_sharded:], dtype=np_dtype), rep_sharding)
            if n_sharded < n_samples
            else None
        )
        return sharded, rem

    raise ValueError(f"Expected 1D or 2D array for time sharding, got shape {arr_np.shape}")


def apply_sphering_sharded_cpu(
    data: np.ndarray,
    mean: Any,
    sphere: Any,
    mesh: Any,
    target_dtype: Any,
    *,
    chunk_size: int = 32_768,
) -> tuple[Any, Any | None, np.ndarray]:
    """Compute whitened data directly into per-device CPU shards without duplicating ``data_white``.

    Computes ``sphere @ (data - mean)`` one shard at a time in bounded-memory
    chunks (reusing a single ``(n_comp, shard_len)`` staging buffer) and places
    each shard directly onto its host CPU device. Also accumulates the exact
    float64 unweighted sum ``sum(data_white, axis=1)`` on the fly.
    """
    from jax.sharding import NamedSharding, PartitionSpec

    data_np = np.asarray(data, dtype=np.float64)
    mean_np = np.asarray(mean, dtype=np.float64)
    sphere_np = np.asarray(sphere, dtype=np.float64)
    n_comp = sphere_np.shape[0]
    n_samples = data_np.shape[1]

    devs = list(mesh.devices.flat)
    p = len(devs)
    shard_len = n_samples // p
    n_sharded = shard_len * p
    np_dtype = np.dtype(jnp.dtype(target_dtype))
    time_sharding = NamedSharding(mesh, PartitionSpec(None, "t"))
    rep_sharding = NamedSharding(mesh, PartitionSpec())

    data_sum_np = np.zeros((n_comp,), dtype=np.float64)
    per_dev = []
    for i, dev in enumerate(devs):
        # Allocate a dedicated buffer per shard: on JAX CPU, device_put may
        # zero-copy alias the NumPy array rather than eagerly copying it.
        buf = np.empty((n_comp, shard_len), dtype=np.float64)
        shard_start = i * shard_len
        for off in range(0, shard_len, chunk_size):
            stop = min(off + chunk_size, shard_len)
            blk = data_np[:, shard_start + off : shard_start + stop] - mean_np[:, None]
            buf[:, off:stop] = sphere_np @ blk
        data_sum_np += buf.sum(axis=1, dtype=np.float64)
        arr_put = buf if np_dtype == np.float64 else buf.astype(np_dtype)
        per_dev.append(jax.device_put(arr_put, dev))

    sharded = jax.make_array_from_single_device_arrays(
        (n_comp, n_sharded), time_sharding, per_dev
    )
    if n_sharded < n_samples:
        rem_blk = sphere_np @ (data_np[:, n_sharded:] - mean_np[:, None])
        data_sum_np += rem_blk.sum(axis=1, dtype=np.float64)
        rem = jax.device_put(np.ascontiguousarray(rem_blk, dtype=np_dtype), rep_sharding)
    else:
        rem = None
    return sharded, rem, data_sum_np


def replicate_on_mesh(tree: Any, mesh: Any) -> Any:
    """Replicate every array leaf in ``tree`` across ``mesh``."""
    from jax.sharding import NamedSharding, PartitionSpec

    rep = NamedSharding(mesh, PartitionSpec())
    return jax.tree.map(lambda x: jax.device_put(x, rep) if x is not None else None, tree)


def detect_cpu_threads() -> int:
    """Estimate active JAX/BLAS CPU thread count from runtime env or OS affinity."""
    for key in ("PJRT_NPROC", "NPROC", "OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
        raw = os.environ.get(key, "").strip()
        if raw:
            try:
                val = int(raw)
                if val >= 1:
                    return val
            except ValueError:
                pass
    try:
        if hasattr(os, "sched_getaffinity"):
            n_aff = len(os.sched_getaffinity(0))
            if n_aff >= 1:
                return n_aff
    except OSError:
        pass
    return max(1, int(os.cpu_count() or 1))


def resolve_cpu_target_block(default_block: int = 4096) -> int:
    """Return CPU cache-blocking target size, optionally thread-aware.

    When ``JAMICA_CPU_THREAD_AWARE_BLOCK=1`` is set on JAX CPU, selects ``1024``
    when active CPU threads ``<= 8`` (staying L3-resident within a single CCD /
    small workstation CPU) and ``default_block`` (``4096``) when ``> 8``
    (amortizing cross-CCD barrier cost). Unset keeps ``default_block`` unchanged.
    """
    if not HAS_JAX:
        return default_block
    raw = os.environ.get("JAMICA_CPU_THREAD_AWARE_BLOCK", "").strip().lower()
    if raw not in ("1", "true", "yes"):
        return default_block
    return 1024 if detect_cpu_threads() <= 8 else default_block


def resolve_sharded_block_size(
    base_block_size: int | None,
    shard_len: int,
    p_devices: int,
    override: int | None = None,
) -> int | None:
    """Choose per-device block size ``B_dev`` keeping ``S = P * B_dev`` bounded."""
    if override is not None:
        return None if override >= shard_len else override
    if base_block_size is None:
        return None
    b_dev = max(64, base_block_size // max(1, p_devices))
    return None if b_dev >= shard_len else b_dev
