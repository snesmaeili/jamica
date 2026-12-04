"""Paired GPU validation driver for Pallas-aware auto chunk sizing (Task 2).

Compares staged jamica source trees (``main``, ``branch``, and optionally ``before_reject``)
across five parts:

- Part A: Real EEG dataset (``pcakeep=64``, ``num_mix_comps=3``, ``chunk_size="auto"``,
  ``estep="auto"``) in ``float64`` and ``mixed``.
- Part B: Second shapes on the EEG dataset (``pcakeep=64, num_mix_comps=8`` and
  ``pcakeep=None, num_mix_comps=3``) in ``float64`` and ``mixed``, ``chunk_size="auto"``.
- Part C: Sample rejection (``do_reject=True``) comparing ``main``, optional
  ``before_reject``, and ``branch`` under ``estep="auto"`` (``float64`` and ``mixed``), plus
  non-kernel ``dtype="mixed"`` + ``estep="fused"`` on ``main`` vs ``branch``. Records
  ``effective_chunk_size_``, rejection-pass chunk sizes passed to
  ``_compute_single_sample_loglik``, ``n_rejected_``, and peak VRAM.
- Part D: Reduced VRAM budget (~5 GiB free via a real device-allocated JAX ``uint8`` array,
  not a mock) on ``pcakeep=64`` ``float64`` to verify auto-chunking scales down gracefully.
- Part E: Full GPU pytest suite (``pytest --backend=gpu -q``) on ``branch``, plus ``branch``'s
  ``test_gpu_auto_chunk_size_prefers_full_batch_for_pallas`` executed against ``main``
  (expected to fail before the auto-chunk fix).

Validation guarantees:
- Fresh Python subprocess per run with ``PYTHONPATH`` and ``cwd`` pinned to the staged tree.
- Alternating ``r1`` and ``r2`` execution order.
- Explicit ``jamica.__file__`` provenance check and SHA-256 source-tree digest per build.
- ``JAMICA_NO_CACHE=1`` enforced in every subprocess.
- Strict ``ptxas`` / miscompilation warning scan across every subprocess that fails the run
  with exit code 2 if any warning is detected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np

EstepMode = Literal["auto", "fused", "classic"]

VALID_PARTS: tuple[str, ...] = ("A", "B", "C", "D", "E")
DATA_REQUIRED_PARTS: frozenset[str] = frozenset({"A", "B", "C", "D"})
REQUIRED_BUILDS: tuple[str, ...] = ("main", "branch")
ALLOWED_BUILDS: tuple[str, ...] = ("main", "branch", "before_reject")
PALLAS_GPU_BUFFER_MULT = 5
AUTO_CHUNK_TEST_REL = (
    "tests/test_pallas_ggd.py::test_gpu_auto_chunk_size_prefers_full_batch_for_pallas"
)


def compute_tree_digest(src_root: str | Path) -> tuple[str, int]:
    """Compute a deterministic SHA-256 digest of all ``jamica/**/*.py`` source files."""
    root = Path(src_root).resolve()
    pkg_dir = root / "jamica"
    if not pkg_dir.is_dir():
        raise ValueError(f"Expected package directory not found: {pkg_dir}")
    files = sorted(p for p in pkg_dir.rglob("*.py") if "__pycache__" not in p.parts)
    if not files:
        raise ValueError(f"No Python files found under {pkg_dir}")
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8") + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest(), len(files)


def probe_build_provenance(src_root: str | Path) -> str:
    """Import ``jamica`` in a fresh subprocess and verify ``jamica.__file__`` is inside src_root."""
    root = Path(src_root).resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root)
    env["JAMICA_NO_CACHE"] = "1"
    probe = subprocess.run(
        [sys.executable, "-c", "import jamica; print(jamica.__file__)"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        raise ValueError(
            f"Failed to import jamica from {root} (rc={probe.returncode}):\n"
            f"STDOUT:\n{probe.stdout}\nSTDERR:\n{probe.stderr}"
        )
    lines = [ln.strip() for ln in probe.stdout.splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty jamica.__file__ probe output for {root}")
    jamica_file = Path(lines[-1]).resolve()
    if not jamica_file.is_relative_to(root):
        raise ValueError(f"Provenance mismatch: imported {jamica_file}, expected under {root}")
    return str(jamica_file)


def parse_build_specs(
    raw_specs: list[str] | None,
    *,
    required: tuple[str, ...],
    allowed: tuple[str, ...] | None = None,
) -> dict[str, dict[str, Any]]:
    """Parse repeatable ``--build NAME=PATH`` flags and validate each staged tree."""
    if not raw_specs:
        raise ValueError(f"At least these --build entries are required: {', '.join(required)}")
    builds: dict[str, dict[str, Any]] = {}
    for entry in raw_specs:
        if "=" not in entry:
            raise ValueError(f"Invalid --build value {entry!r}; expected NAME=PATH")
        name, raw_path = entry.split("=", 1)
        name = name.strip()
        raw_path = raw_path.strip()
        if not name or not raw_path:
            raise ValueError(f"Invalid --build value {entry!r}; both NAME and PATH must be set")
        if allowed is not None and name not in allowed:
            raise ValueError(f"Unknown build name {name!r}; allowed names: {', '.join(allowed)}")
        if name in builds:
            raise ValueError(f"Duplicate --build name: {name!r}")
        src_path = Path(raw_path).expanduser().resolve()
        if not src_path.is_dir():
            raise ValueError(
                f"Build {name!r} path does not exist or is not a directory: {src_path}"
            )
        init_py = src_path / "jamica" / "__init__.py"
        if not init_py.is_file():
            raise ValueError(f"Build {name!r} is missing {init_py}")
        digest, n_py = compute_tree_digest(src_path)
        jamica_file = probe_build_provenance(src_path)
        builds[name] = {
            "src_root": str(src_path),
            "label": src_path.name,
            "jamica_file": jamica_file,
            "source_digest": digest,
            "source_py_files": n_py,
        }
    missing = [req for req in required if req not in builds]
    if missing:
        raise ValueError(f"Missing required --build name(s): {', '.join(missing)}")
    return builds


def parse_parts(parts_str: str, valid_parts: tuple[str, ...]) -> list[str]:
    """Parse comma-separated part letters (e.g. ``A,B,C,D,E``)."""
    parts: list[str] = []
    for tok in parts_str.split(","):
        p = tok.strip().upper()
        if not p:
            continue
        if p not in valid_parts:
            raise ValueError(f"Unknown part {p!r}; valid parts: {', '.join(valid_parts)}")
        if p not in parts:
            parts.append(p)
    if not parts:
        raise ValueError(f"At least one part must be selected from: {', '.join(valid_parts)}")
    return parts


def find_ptxas_warnings(text: str) -> list[str]:
    """Return lines mentioning ptxas or miscompilation, ignoring JSON payload markers."""
    warnings: list[str] = []
    for ln in (text or "").splitlines():
        if ln.startswith("RECORD_JSON:"):
            continue
        low = ln.lower()
        if "ptxas" in low or "miscompil" in low:
            warnings.append(ln)
    return warnings


def get_ptxas_version() -> str:
    """Return the active ``ptxas`` version string, or ``unavailable`` when absent."""
    try:
        p = subprocess.run(["ptxas", "--version"], capture_output=True, text=True, check=False)
        for line in (p.stdout + "\n" + p.stderr).splitlines():
            if "release" in line.lower() or "V12." in line or "V13." in line:
                return line.strip()
        lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
        return lines[-1] if lines else "unknown"
    except OSError as exc:
        return f"unavailable ({exc.__class__.__name__})"


def get_gpu_slice() -> str:
    """Return the output of ``nvidia-smi -L``, or ``unavailable`` when absent."""
    try:
        p = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
        lines = [line.strip() for line in p.stdout.splitlines() if line.strip()]
        return " | ".join(lines) if lines else "none"
    except OSError as exc:
        return f"unavailable ({exc.__class__.__name__})"


def estimate_per_chunk_bytes(
    *,
    n_comp: int,
    n_mix: int,
    eff_samples: int,
    dtype_str: str,
    use_pallas_formula: bool,
) -> int:
    """Compute the per-chunk working-set estimate for Pallas or XLA E-step."""
    dtype_size = 4 if dtype_str in ("float32", "mixed") else 8
    if use_pallas_formula:
        bps = (1 + PALLAS_GPU_BUFFER_MULT * n_comp) * dtype_size
    else:
        bps = (1 + 2 * n_comp + 11 * n_comp * n_mix) * dtype_size
    return int(bps * eff_samples)


def _parse_estep(value: str) -> EstepMode:
    if value == "auto":
        return "auto"
    if value == "fused":
        return "fused"
    if value == "classic":
        return "classic"
    raise ValueError(f"Invalid estep mode: {value!r}")


def child_run(spec_json: str) -> None:
    """Execute one isolated GPU auto-chunking benchmark run inside a fresh subprocess."""
    spec: dict[str, Any] = json.loads(spec_json)
    src_root = str(spec["src_root"])

    import jamica
    import jamica.solver as solver_mod
    from jamica.backend import jax, jnp

    digest, n_py = compute_tree_digest(src_root)
    jamica_file = Path(jamica.__file__).resolve()
    if not jamica_file.is_relative_to(Path(src_root).resolve()):
        raise RuntimeError(f"Imported wrong jamica: {jamica_file} not under {src_root}")
    gpu_devs = [d for d in jax.devices() if d.platform == "gpu"]
    if not gpu_devs:
        raise RuntimeError(f"No GPU device found: {jax.devices()}")

    x_data = np.load(str(spec["data_path"]))
    pcakeep = spec.get("pcakeep")
    n_comp = int(x_data.shape[0] if pcakeep is None else min(int(pcakeep), x_data.shape[0]))
    n_samples = int(x_data.shape[1])
    n_mix = int(spec.get("num_mix_comps", 3))
    dtype_str = str(spec["dtype"])
    estep_mode = _parse_estep(str(spec.get("estep", "auto")))
    do_reject = bool(spec.get("do_reject", False))
    target_free_gib = spec.get("target_free_gib")

    # Optional real VRAM reservation (Part D — allocates a real device buffer, not a mock).
    dummy_arr = None
    mem_before_dummy = gpu_devs[0].memory_stats() or {}
    bytes_limit = int(mem_before_dummy.get("bytes_limit", 0))
    bytes_in_use_before_dummy = int(mem_before_dummy.get("bytes_in_use", 0))
    dummy_bytes = 0
    free_after_dummy = max(0, bytes_limit - bytes_in_use_before_dummy)
    bytes_in_use_after_dummy = bytes_in_use_before_dummy
    pre_fit_estimate_budget_bytes = min(int(free_after_dummy * 0.25), int(4.0 * 1024**3))

    if target_free_gib is not None:
        target_free_bytes = int(float(target_free_gib) * (1024**3))
        free_before = max(0, bytes_limit - bytes_in_use_before_dummy)
        dummy_bytes = max(0, free_before - target_free_bytes)
        if dummy_bytes > 0:
            dummy_arr = jnp.zeros((dummy_bytes,), dtype=jnp.uint8)
            dummy_arr.block_until_ready()
        mem_after_dummy = gpu_devs[0].memory_stats() or {}
        bytes_in_use_after_dummy = int(mem_after_dummy.get("bytes_in_use", 0))
        free_after_dummy = max(0, bytes_limit - bytes_in_use_after_dummy)
        pre_fit_estimate_budget_bytes = min(int(free_after_dummy * 0.25), int(4.0 * 1024**3))

    # Wrap _gpu_memory_budget_bytes to log the actual budget(s) jamica sees during fit().
    orig_gpu_budget_fn = solver_mod._gpu_memory_budget_bytes
    actual_gpu_memory_budgets_bytes: list[float | None] = []

    def _spy_gpu_budget(memory_fraction: float = 0.25, *, device: Any = None) -> float | None:
        val = (
            orig_gpu_budget_fn(memory_fraction, device=device)
            if device is not None
            else orig_gpu_budget_fn(memory_fraction)
        )
        actual_gpu_memory_budgets_bytes.append(None if val is None else float(val))
        return val

    solver_mod._gpu_memory_budget_bytes = _spy_gpu_budget

    # On builds with _choose_chunk_size_with_source, wrap it to log each (chunk, used_pallas).
    choose_chunk_size_calls: list[dict[str, int | bool]] | None = None
    if hasattr(solver_mod, "_choose_chunk_size_with_source"):
        orig_choose_with_source = solver_mod._choose_chunk_size_with_source
        choose_chunk_size_calls = []

        def _spy_choose_with_source(*args: Any, **kwargs: Any) -> tuple[int, bool]:
            chunk_val, used_pallas_val = orig_choose_with_source(*args, **kwargs)
            assert choose_chunk_size_calls is not None
            choose_chunk_size_calls.append(
                {"chunk": int(chunk_val), "used_pallas": bool(used_pallas_val)}
            )
            return chunk_val, used_pallas_val

        solver_mod._choose_chunk_size_with_source = _spy_choose_with_source

    # Spy on _compute_single_sample_loglik to record rejection chunk_size.
    orig_loglik = solver_mod._compute_single_sample_loglik
    seen_reject_chunks: list[int | None] = []

    def _spy_loglik(*args: Any, **kwargs: Any) -> Any:
        seen_reject_chunks.append(kwargs.get("chunk_size"))
        return orig_loglik(*args, **kwargs)

    if do_reject:
        solver_mod._compute_single_sample_loglik = _spy_loglik

    cfg = jamica.AmicaConfig(
        num_models=1,
        num_mix_comps=n_mix,
        pcakeep=pcakeep,
        max_iter=int(spec["max_iter"]),
        do_newton=bool(spec.get("do_newton", True)),
        newt_start=int(spec.get("newt_start", 50)),
        use_min_dll=False,
        use_grad_norm=False,
        fix_init=True,
        dtype=dtype_str,
        chunk_size="auto",
        estep=estep_mode,
        do_reject=do_reject,
        rejstart=int(spec.get("rejstart", 2)),
        rejint=int(spec.get("rejint", 3)),
        numrej=int(spec.get("numrej", 3)),
    )

    t0 = time.perf_counter()
    solver = jamica.Amica(cfg, random_state=42)
    res = solver.fit(x_data)
    wall_s = time.perf_counter() - t0

    if do_reject and not seen_reject_chunks:
        print(
            f"ERROR: do_reject=True but _compute_single_sample_loglik was never called "
            f"(n_iter={res.n_iter}, rejstart={cfg.rejstart})",
            file=sys.stderr,
        )
        sys.exit(3)

    mem_stats = gpu_devs[0].memory_stats() or {}
    peak_bytes = int(mem_stats.get("peak_bytes_in_use", 0))
    # Keep dummy_arr live on device until after fit() and memory_stats().
    dummy_nbytes_guard = int(dummy_arr.size) if dummy_arr is not None else 0
    if dummy_arr is not None:
        _ = int(dummy_arr[0])

    eff_chunk = getattr(solver, "effective_chunk_size_", None)
    eff_samples = n_samples if eff_chunk is None else int(eff_chunk)
    estep_dtype_size = 4 if dtype_str in ("float32", "mixed") else 8
    data_white_bytes = int(n_comp * n_samples * estep_dtype_size)

    estep_used_pallas: bool | None = None
    estimate_formula: str | None = None
    est_chunk_bytes: int | None = None
    if choose_chunk_size_calls is not None and len(choose_chunk_size_calls) > 0:
        estep_used_pallas = bool(choose_chunk_size_calls[0]["used_pallas"])
        estimate_formula = "pallas" if estep_used_pallas else "xla"
        est_chunk_bytes = estimate_per_chunk_bytes(
            n_comp=n_comp,
            n_mix=n_mix,
            eff_samples=eff_samples,
            dtype_str=dtype_str,
            use_pallas_formula=estep_used_pallas,
        )
    elif not hasattr(solver_mod, "_PALLAS_GPU_BUFFER_MULT"):
        estimate_formula = "xla"
        est_chunk_bytes = estimate_per_chunk_bytes(
            n_comp=n_comp,
            n_mix=n_mix,
            eff_samples=eff_samples,
            dtype_str=dtype_str,
            use_pallas_formula=False,
        )

    fit_peak_above_dummy = max(0, peak_bytes - bytes_in_use_after_dummy)
    fit_hot_peak_approx = max(0, fit_peak_above_dummy - data_white_bytes)

    it = np.asarray(res.iteration_times, dtype=np.float64)
    n_iter_int = int(res.n_iter)
    if n_iter_int <= 60 or it.size <= 60:
        steady_ms: float | None = None
        stopped_before_iter_60 = True
    else:
        steady_ms = round(float(np.median(it[60:]) * 1000.0), 4)
        stopped_before_iter_60 = False
    pre_ms: float | None = round(float(np.median(it[5:45]) * 1000.0), 4) if it.size > 45 else None

    ll = np.asarray(res.log_likelihood, dtype=np.float64)

    rec: dict[str, Any] = {
        **{k: v for k, v in spec.items() if k not in ("src_root", "data_path")},
        "status": "ok",
        "returncode": 0,
        "oom_detected": False,
        "jamica_file": str(jamica_file),
        "source_digest": digest,
        "source_py_files": n_py,
        "jax_version": jax.__version__,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "jamica_no_cache": os.environ.get("JAMICA_NO_CACHE", ""),
        "n_components": n_comp,
        "n_samples": n_samples,
        "effective_chunk_size": eff_chunk,
        "choose_chunk_size_calls": choose_chunk_size_calls,
        "estep_used_pallas": estep_used_pallas,
        "actual_gpu_memory_budgets_bytes": actual_gpu_memory_budgets_bytes,
        "actual_gpu_memory_budgets_gib": [
            None if b is None else round(b / (1024.0**3), 5)
            for b in actual_gpu_memory_budgets_bytes
        ],
        "rejection_chunk_sizes_seen": seen_reject_chunks,
        "n_rejected_": int(getattr(res, "n_rejected_", 0)),
        "n_iter": n_iter_int,
        "stopped_before_iter_60": stopped_before_iter_60,
        "final_ll": float(ll[-1]),
        "steady_ms_per_iter": steady_ms,
        "pre_newton_ms_per_iter": pre_ms,
        "wall_s": round(wall_s, 4),
        "bytes_limit": bytes_limit,
        "bytes_in_use_before_dummy": bytes_in_use_before_dummy,
        "dummy_bytes": dummy_nbytes_guard,
        "bytes_in_use_after_dummy": bytes_in_use_after_dummy,
        "free_after_dummy_bytes": free_after_dummy,
        "free_after_dummy_gib": round(free_after_dummy / (1024.0**3), 5),
        "pre_fit_estimate_budget_bytes": pre_fit_estimate_budget_bytes,
        "pre_fit_estimate_budget_gib": round(pre_fit_estimate_budget_bytes / (1024.0**3), 5),
        "peak_bytes_in_use": peak_bytes,
        "peak_vram_gib": round(peak_bytes / (1024.0**3), 5),
        "fit_peak_above_dummy_bytes": fit_peak_above_dummy,
        "fit_peak_above_dummy_gib": round(fit_peak_above_dummy / (1024.0**3), 5),
        "data_white_bytes": data_white_bytes,
        "data_white_gib": round(data_white_bytes / (1024.0**3), 5),
        "estimate_formula": estimate_formula,
        "estimated_per_chunk_bytes": est_chunk_bytes,
        "estimated_per_chunk_gib": round(est_chunk_bytes / (1024.0**3), 5)
        if est_chunk_bytes is not None
        else None,
        "peak_over_estimate": round(fit_peak_above_dummy / est_chunk_bytes, 4)
        if (est_chunk_bytes is not None and est_chunk_bytes > 0)
        else None,
        "hot_peak_approx_over_estimate": round(fit_hot_peak_approx / est_chunk_bytes, 4)
        if (est_chunk_bytes is not None and est_chunk_bytes > 0)
        else None,
    }
    print("RECORD_JSON:" + json.dumps(rec))


def invoke_child(spec: dict[str, Any]) -> dict[str, Any]:
    """Launch a fresh subprocess for one run and collect its JSON record, OOM flag, and warnings."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(spec["src_root"])
    env["JAMICA_NO_CACHE"] = "1"
    p = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--child", json.dumps(spec)],
        cwd=str(spec["src_root"]),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    stderr_text = p.stderr or ""
    stdout_text = p.stdout or ""
    ptxas_warns = find_ptxas_warnings(stderr_text + "\n" + stdout_text)
    oom_detected = (
        "RESOURCE_EXHAUSTED" in stderr_text
        or "out of memory" in stderr_text.lower()
        or "RESOURCE_EXHAUSTED" in stdout_text
        or "out of memory" in stdout_text.lower()
    )

    rec: dict[str, Any] | None = None
    if p.returncode == 0:
        for ln in stdout_text.splitlines():
            if ln.startswith("RECORD_JSON:"):
                rec = json.loads(ln[len("RECORD_JSON:") :])
                break

    if p.returncode != 0 or rec is None:
        return {
            **{k: v for k, v in spec.items() if k not in ("src_root", "data_path")},
            "status": "failed",
            "returncode": int(p.returncode),
            "oom_detected": bool(oom_detected),
            "stderr_tail_40": stderr_text.splitlines()[-40:],
            "ptxas_warnings": ptxas_warns,
        }

    rec["ptxas_warnings"] = ptxas_warns
    return rec


def run_pytest(
    cwd: str,
    py_path: str,
    pytest_args: list[str],
    log_path: Path,
    label: str,
    *,
    expected_fail: bool = False,
) -> dict[str, Any]:
    """Run pytest in an isolated subprocess with provenance and ptxas-warning checks."""
    digest, n_py = compute_tree_digest(py_path)
    jamica_file = probe_build_provenance(py_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = py_path
    env["JAMICA_NO_CACHE"] = "1"
    p = subprocess.run(
        [sys.executable, "-m", "pytest", *pytest_args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    ptxas_warns = find_ptxas_warnings((p.stderr or "") + "\n" + (p.stdout or ""))
    header = (
        f"jamica.__file__={jamica_file}\n"
        f"label={label}\n"
        f"source_digest={digest} ({n_py} .py files)\n"
        f"cwd={cwd}\n"
        f"PYTHONPATH={py_path}\n"
        f"JAMICA_NO_CACHE=1\n"
        f"cmd=pytest {' '.join(pytest_args)}\n"
        f"expected_fail={expected_fail}\n"
        f"returncode={p.returncode}\n"
        f"ptxas_warnings={len(ptxas_warns)}\n" + "=" * 72 + "\n"
    )
    log_path.write_text(header + p.stdout + "\n--- STDERR ---\n" + p.stderr, encoding="utf-8")
    summary_line = ""
    for ln in reversed(p.stdout.splitlines()):
        if "passed" in ln or "failed" in ln or "error" in ln:
            summary_line = ln.strip()
            break
    return {
        "log_file": str(log_path),
        "jamica_file": jamica_file,
        "label": label,
        "source_digest": digest,
        "expected_fail": expected_fail,
        "returncode": p.returncode,
        "summary_line": summary_line,
        "ptxas_warnings": ptxas_warns,
    }


def _round_orders(rounds: int, names: tuple[str, ...]) -> list[tuple[int, tuple[str, ...]]]:
    all_orders = [(1, names), (2, tuple(reversed(names)))]
    return all_orders[:rounds]


def build_run_matrix(
    *,
    builds: dict[str, dict[str, Any]],
    parts: list[str],
    rounds: int,
    quick: bool,
    max_iter_override: int | None,
    data_path: str | None,
) -> dict[str, list[dict[str, Any]]]:
    """Construct the planned per-part execution matrix."""
    two_way = _round_orders(rounds, ("main", "branch"))
    three_way_names = (
        ("main", "before_reject", "branch") if "before_reject" in builds else ("main", "branch")
    )
    part_c_orders = _round_orders(rounds, three_way_names)

    matrix: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": [], "D": [], "E": []}

    if "A" in parts:
        max_iter_a = max_iter_override if max_iter_override is not None else (70 if quick else 200)
        for rnd, order in two_way:
            for dtype_str in ("float64", "mixed"):
                for bname in order:
                    matrix["A"].append(
                        {
                            "part": "A_eeg_64",
                            "round": rnd,
                            "build": bname,
                            "src_root": builds[bname]["src_root"],
                            "label": builds[bname]["label"],
                            "data_path": data_path,
                            "pcakeep": 64,
                            "num_mix_comps": 3,
                            "dtype": dtype_str,
                            "estep": "auto",
                            "max_iter": max_iter_a,
                            "do_newton": True,
                            "newt_start": 50,
                            "do_reject": False,
                        }
                    )

    if "B" in parts:
        max_iter_b = max_iter_override if max_iter_override is not None else (70 if quick else 100)
        second_shapes: list[tuple[str, int | None, int]] = [
            ("B_nmix8_64", 64, 8),
            ("B_ncomp_all_nmix3", None, 3),
        ]
        if quick:
            second_shapes = [second_shapes[0]]
        for rnd, order in two_way:
            for shape_tag, pcakeep_val, nmix_val in second_shapes:
                for dtype_str in ("float64", "mixed"):
                    for bname in order:
                        matrix["B"].append(
                            {
                                "part": shape_tag,
                                "round": rnd,
                                "build": bname,
                                "src_root": builds[bname]["src_root"],
                                "label": builds[bname]["label"],
                                "data_path": data_path,
                                "pcakeep": pcakeep_val,
                                "num_mix_comps": nmix_val,
                                "dtype": dtype_str,
                                "estep": "auto",
                                "max_iter": max_iter_b,
                                "do_newton": True,
                                "newt_start": 50,
                                "do_reject": False,
                            }
                        )

    if "C" in parts:
        max_iter_c = max_iter_override if max_iter_override is not None else (15 if quick else 20)
        for rnd, order in part_c_orders:
            for dtype_str in ("float64", "mixed"):
                for bname in order:
                    matrix["C"].append(
                        {
                            "part": "C_reject_auto",
                            "round": rnd,
                            "build": bname,
                            "src_root": builds[bname]["src_root"],
                            "label": builds[bname]["label"],
                            "data_path": data_path,
                            "pcakeep": 64,
                            "num_mix_comps": 3,
                            "dtype": dtype_str,
                            "estep": "auto",
                            "max_iter": max_iter_c,
                            "do_newton": False,
                            "do_reject": True,
                            "rejstart": 2,
                            "rejint": 3,
                            "numrej": 3,
                        }
                    )
        for rnd, order in two_way:
            for bname in order:
                matrix["C"].append(
                    {
                        "part": "C_reject_mixed_fused",
                        "round": rnd,
                        "build": bname,
                        "src_root": builds[bname]["src_root"],
                        "label": builds[bname]["label"],
                        "data_path": data_path,
                        "pcakeep": 64,
                        "num_mix_comps": 3,
                        "dtype": "mixed",
                        "estep": "fused",
                        "max_iter": max_iter_c,
                        "do_newton": False,
                        "do_reject": True,
                        "rejstart": 2,
                        "rejint": 3,
                        "numrej": 3,
                    }
                )

    if "D" in parts:
        max_iter_d = max_iter_override if max_iter_override is not None else (70 if quick else 100)
        for rnd, order in two_way:
            for bname in order:
                matrix["D"].append(
                    {
                        "part": "D_reduced_budget_5gib",
                        "round": rnd,
                        "build": bname,
                        "src_root": builds[bname]["src_root"],
                        "label": builds[bname]["label"],
                        "data_path": data_path,
                        "pcakeep": 64,
                        "num_mix_comps": 3,
                        "dtype": "float64",
                        "estep": "auto",
                        "max_iter": max_iter_d,
                        "do_newton": True,
                        "newt_start": 50,
                        "do_reject": False,
                        "target_free_gib": 5.0,
                    }
                )

    if "E" in parts:
        branch_test_node = f"{builds['branch']['src_root']}/{AUTO_CHUNK_TEST_REL}"
        if quick:
            matrix["E"] = [
                {
                    "part": "E",
                    "name": "branch_targeted_auto_chunk",
                    "build": "branch",
                    "expected_fail": False,
                    "pytest_args": ["--backend=gpu", "-q", AUTO_CHUNK_TEST_REL],
                },
                {
                    "part": "E",
                    "name": "main_expected_fail_auto_chunk_test",
                    "build": "main",
                    "expected_fail": True,
                    "pytest_args": ["--backend=gpu", "-q", branch_test_node],
                },
            ]
        else:
            matrix["E"] = [
                {
                    "part": "E",
                    "name": "branch_full_gpu",
                    "build": "branch",
                    "expected_fail": False,
                    "pytest_args": ["--backend=gpu", "-q"],
                },
                {
                    "part": "E",
                    "name": "main_expected_fail_auto_chunk_test",
                    "build": "main",
                    "expected_fail": True,
                    "pytest_args": ["--backend=gpu", "-q", branch_test_node],
                },
            ]

    return matrix


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    ap = argparse.ArgumentParser(
        description="Paired GPU validation driver for Pallas-aware auto chunk sizing (Task 2)."
    )
    ap.add_argument(
        "--build",
        action="append",
        metavar="NAME=PATH",
        help=(
            "Staged jamica source tree (repeatable; requires main=... and branch=..., "
            "optional before_reject=...)."
        ),
    )
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        metavar="PATH",
        help="Output directory for JSON results and pytest logs (required unless --dry-run).",
    )
    ap.add_argument(
        "--data",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to EEG .npy file (required when parts A, B, C, or D are selected).",
    )
    ap.add_argument(
        "--parts",
        type=str,
        default=",".join(VALID_PARTS),
        help="Comma-separated parts to execute (subset of A,B,C,D,E; default: A,B,C,D,E).",
    )
    ap.add_argument(
        "--rounds",
        type=int,
        choices=(1, 2),
        default=2,
        help="Number of rounds (2 = alternating r1/r2 order; default: 2).",
    )
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Use a compact matrix and shorter iteration budgets for smoke validation.",
    )
    ap.add_argument(
        "--max-iter",
        type=int,
        default=None,
        metavar="N",
        help="Override max_iter for all benchmark fits.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate builds, provenance, digests, and arguments; print planned matrix and exit.",
    )
    ap.add_argument("--child", type=str, default=None, help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> None:
    """Entry point for the Task 2 GPU validation driver."""
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.child is not None:
        child_run(args.child)
        return

    if args.max_iter is not None and args.max_iter <= 0:
        ap.error("--max-iter must be a positive integer")

    parts: list[str] = []
    builds: dict[str, dict[str, Any]] = {}
    try:
        parts = parse_parts(args.parts, VALID_PARTS)
        builds = parse_build_specs(args.build, required=REQUIRED_BUILDS, allowed=ALLOWED_BUILDS)
    except ValueError as exc:
        ap.error(str(exc))

    needs_data = any(p in DATA_REQUIRED_PARTS for p in parts)
    data_path_resolved: str | None = None
    if args.data is not None:
        dp = Path(args.data).expanduser().resolve()
        if not dp.is_file():
            ap.error(f"--data file does not exist: {dp}")
        data_path_resolved = str(dp)
    elif needs_data:
        req = ", ".join(p for p in parts if p in DATA_REQUIRED_PARTS)
        ap.error(f"--data PATH is required for selected part(s): {req}")

    if not args.dry_run and args.out is None:
        ap.error("--out PATH is required unless --dry-run is set")

    out_dir_str = str(Path(args.out).expanduser().resolve()) if args.out is not None else None
    matrix = build_run_matrix(
        builds=builds,
        parts=parts,
        rounds=args.rounds,
        quick=args.quick,
        max_iter_override=args.max_iter,
        data_path=data_path_resolved,
    )

    if args.dry_run:
        sanitized_matrix = {
            k: [{fk: fv for fk, fv in item.items() if fk != "src_root"} for item in items]
            for k, items in matrix.items()
            if items
        }
        total_runs = sum(len(v) for v in sanitized_matrix.values())
        plan = {
            "dry_run": True,
            "driver": Path(__file__).name,
            "parts": parts,
            "rounds": args.rounds,
            "quick": args.quick,
            "max_iter_override": args.max_iter,
            "out_dir": out_dir_str,
            "data_path": data_path_resolved,
            "jamica_no_cache": "1",
            "builds": builds,
            "planned_matrix": sanitized_matrix,
            "total_planned_runs": total_runs,
        }
        print(json.dumps(plan, indent=2))
        return

    assert out_dir_str is not None
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {
        "job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "node": os.environ.get("SLURMD_NODENAME", platform.node()),
        "gpu_slice": get_gpu_slice(),
        "ptxas_version": get_ptxas_version(),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "jamica_no_cache": "1",
        "parts": parts,
        "rounds": args.rounds,
        "quick": args.quick,
        "max_iter_override": args.max_iter,
        "data_path": data_path_resolved,
        "builds": builds,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("META:", json.dumps(meta, indent=2), flush=True)

    all_ptxas_warnings: list[dict[str, Any]] = []
    failed_runs: list[dict[str, Any]] = []
    pytest_failures: list[dict[str, Any]] = []

    def _run_and_record(spec: dict[str, Any], bucket: list[dict[str, Any]], json_name: str) -> None:
        label = (
            f"{spec['part']}/r{spec['round']}/{spec['build']}/{spec['dtype']}"
            f"/estep={spec.get('estep', 'auto')}"
        )
        print(
            f"[RUN] {label} pcakeep={spec.get('pcakeep')} n_mix={spec.get('num_mix_comps', 3)} "
            f"do_reject={spec.get('do_reject', False)} "
            f"target_free_gib={spec.get('target_free_gib')}",
            flush=True,
        )
        rec = invoke_child(spec)
        bucket.append(rec)
        if rec.get("ptxas_warnings"):
            all_ptxas_warnings.append({"label": label, "warnings": rec["ptxas_warnings"]})
        if rec.get("status") != "ok":
            failed_runs.append(
                {
                    "label": label,
                    "part": spec["part"],
                    "round": spec["round"],
                    "build": spec["build"],
                    "dtype": spec["dtype"],
                    "returncode": rec.get("returncode"),
                    "oom_detected": rec.get("oom_detected"),
                }
            )
            print(
                f"  -> FAILED rc={rec.get('returncode')} oom={rec.get('oom_detected')} "
                f"ptxas_warn={len(rec.get('ptxas_warnings', []))}",
                flush=True,
            )
        else:
            print(
                f"  -> eff_chunk={rec['effective_chunk_size']} "
                f"used_pallas={rec['estep_used_pallas']} "
                f"rej_chunks={rec['rejection_chunk_sizes_seen']} n_rej={rec['n_rejected_']} "
                f"n_iter={rec['n_iter']} steady_ms={rec['steady_ms_per_iter']} "
                f"peak_gib={rec['peak_vram_gib']} "
                f"above_dummy_gib={rec['fit_peak_above_dummy_gib']} "
                f"est_gib={rec['estimated_per_chunk_gib']} ({rec['estimate_formula']}) "
                f"peak/est={rec['peak_over_estimate']} "
                f"ptxas_warn={len(rec['ptxas_warnings'])}",
                flush=True,
            )
        (out_dir / json_name).write_text(json.dumps(bucket, indent=2), encoding="utf-8")

    part_files = {
        "A": "part_a_eeg_64.json",
        "B": "part_b_second_shapes.json",
        "C": "part_c_rejection.json",
        "D": "part_d_reduced_budget.json",
    }
    for part_key in ("A", "B", "C", "D"):
        if part_key in parts:
            bucket: list[dict[str, Any]] = []
            for spec in matrix[part_key]:
                _run_and_record(spec, bucket, part_files[part_key])

    if "E" in parts:
        part_e: dict[str, dict[str, Any]] = {}
        for pspec in matrix["E"]:
            name = str(pspec["name"])
            bname = str(pspec["build"])
            expected_fail = bool(pspec["expected_fail"])
            res_p = run_pytest(
                cwd=builds[bname]["src_root"],
                py_path=builds[bname]["src_root"],
                pytest_args=list(pspec["pytest_args"]),
                log_path=out_dir / f"pytest_{name}.log",
                label=builds[bname]["label"],
                expected_fail=expected_fail,
            )
            part_e[name] = res_p
            if res_p["ptxas_warnings"]:
                all_ptxas_warnings.append(
                    {"label": f"E/{name}", "warnings": res_p["ptxas_warnings"]}
                )
            if not expected_fail and res_p["returncode"] != 0:
                pytest_failures.append(
                    {
                        "name": name,
                        "returncode": res_p["returncode"],
                        "summary_line": res_p["summary_line"],
                    }
                )
        (out_dir / "part_e_pytest.json").write_text(json.dumps(part_e, indent=2), encoding="utf-8")
        print("PART_E:", json.dumps(part_e, indent=2), flush=True)

    summary = {
        "failed_run_count": len(failed_runs),
        "failed_runs": failed_runs,
        "pytest_failure_count": len(pytest_failures),
        "pytest_failures": pytest_failures,
        "ptxas_warning_count": len(all_ptxas_warnings),
        "ptxas_warnings": all_ptxas_warnings,
    }
    (out_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    exit_code = 0
    if all_ptxas_warnings:
        print(
            "ERROR: ptxas warnings detected!",
            json.dumps(all_ptxas_warnings, indent=2),
            file=sys.stderr,
        )
        exit_code = 2
    if pytest_failures:
        print(
            "ERROR: pytest verification failed:",
            json.dumps(pytest_failures, indent=2),
            file=sys.stderr,
        )
        exit_code = exit_code or 1
    if failed_runs:
        print(
            f"ERROR: {len(failed_runs)} child run(s) failed:",
            json.dumps(failed_runs, indent=2),
            file=sys.stderr,
        )
        exit_code = exit_code or 1

    if exit_code != 0:
        sys.exit(exit_code)
    print(
        "ALL PARTS COMPLETED CLEANLY WITH 0 PTXAS WARNINGS AND 0 FAILED RUNS.",
        flush=True,
    )


if __name__ == "__main__":
    main()
