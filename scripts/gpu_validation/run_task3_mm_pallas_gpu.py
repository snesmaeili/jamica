"""Paired GPU validation driver for the multi-model Pallas/Triton E-step (Task 3).

Compares staged jamica source trees (``main`` and ``branch``) across four parts:

- Part A (correctness, real EEG, ``pcakeep=64``, ``chunk_size=131072``):
  - A1 1-iter: ``branch`` ``estep="auto"`` (kernel) vs. ``estep="fused"`` (XLA),
    ``num_models`` in ``{2, 3}``, ``dtype`` in ``{"float64", "float32"}``, verifying
    ``max|W_kernel - W_xla| <= 1e-10 * max|W_xla|`` (``float64``) and
    ``err_kernel <= 2 * err_xla`` against the ``float64`` fused reference (``float32``),
    plus kernel dispatch verification.
  - A1 50-iter: ``branch`` ``estep="auto"`` vs. ``estep="fused"`` (``max_iter=50``,
    ``do_newton=True``, ``newt_start=50``), comparing final ``W``, ``LL``, ``gm_``,
    and ``model_posteriors_``.
  - A2 bit-identity: ``branch`` ``estep="fused"`` vs. ``main`` ``estep="fused"``
    (``max_iter=50``, alternating ``r1``/``r2`` order, ``--xla_gpu_deterministic_ops=true``
    appended to ``XLA_FLAGS``), verifying bit-for-bit ``W`` SHA-256 identity.
- Part B (speed):
  - ``main`` vs. ``branch``, ``estep="auto"``, ``num_models`` in ``{2, 3}``,
    ``dtype`` in ``{"float64", "float32"}``, ``max_iter=200``, ``do_newton=True``,
    ``newt_start=50``, ``chunk_size=131072``, alternating ``r1``/``r2`` order.
    Computes ``steady_ms_per_iter = median(it[60:]) * 1000`` and ``branch/main`` ratio.
- Part C (memory per sample):
  - ``branch``, ``estep="auto"``, ``num_models`` in ``{2, 3}``,
    ``dtype`` in ``{"float64", "float32"}``, ``max_iter=5``,
    ``chunk_size`` in ``{None, 131072}``. Reports both full-fit ``peak_bytes_in_use``
    and EM-only ``peak_bytes_before_posteriors`` alongside XLA and single-model Pallas
    formulas.
- Part D (tests):
  - Full GPU pytest suite (``pytest --backend=gpu -q``) on ``branch`` and ``main``
    (or targeted multi-model GPU kernel tests in ``--quick`` mode), asserting
    ``jamica.__file__`` provenance and scanning for ``ptxas`` warnings.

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
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Literal

import numpy as np

EstepMode = Literal["auto", "fused", "classic"]

VALID_PARTS: tuple[str, ...] = ("A", "B", "C", "D")
DATA_REQUIRED_PARTS: frozenset[str] = frozenset({"A", "B", "C"})
REQUIRED_BUILDS: tuple[str, ...] = ("main", "branch")
ALLOWED_BUILDS: tuple[str, ...] = ("main", "branch")
DEFAULT_DTYPES: tuple[str, ...] = ("float64", "float32")
DEFAULT_MODELS: tuple[int, ...] = (2, 3)
DEFAULT_CHUNK_SIZE = 131072
SINGLE_MODEL_PALLAS_BUFFER_MULT = 5
TARGETED_MM_GPU_TEST_EXPR = "test_gpu_pallas_mm"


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
    """Parse comma-separated part letters (e.g. ``A,B,C,D``)."""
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


def array_sha256(arr: np.ndarray) -> str:
    """Return a deterministic SHA-256 digest of a NumPy array's dtype, shape, and bytes."""
    c_arr = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{c_arr.dtype.str}:{c_arr.shape}:".encode())
    h.update(c_arr.tobytes())
    return h.hexdigest()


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


def xla_formula_bps(n_comp: int, n_mix: int, num_models: int, dtype_size: int) -> int:
    """Compute the XLA E-step per-sample byte estimate."""
    return int((1 + 2 * n_comp + 11 * n_comp * n_mix * num_models) * dtype_size)


def single_model_kernel_formula_bps(n_comp: int, dtype_size: int) -> int:
    """Compute the single-model register-resident Pallas kernel per-sample byte estimate."""
    return int((1 + SINGLE_MODEL_PALLAS_BUFFER_MULT * n_comp) * dtype_size)


def _parse_estep(value: str) -> EstepMode:
    if value == "auto":
        return "auto"
    if value == "fused":
        return "fused"
    if value == "classic":
        return "classic"
    raise ValueError(f"Invalid estep mode: {value!r}")


def child_run(spec_json: str) -> None:
    """Execute one isolated GPU multi-model benchmark run inside a fresh subprocess."""
    spec: dict[str, Any] = json.loads(spec_json)
    src_root = str(spec["src_root"])
    dtype_str = str(spec["dtype"])

    import jamica
    import jamica.multimodel as mm_mod
    from jamica import Amica, AmicaConfig
    from jamica.backend import jax

    digest, n_py = compute_tree_digest(src_root)
    jamica_file = Path(jamica.__file__).resolve()
    if not jamica_file.is_relative_to(Path(src_root).resolve()):
        raise RuntimeError(f"Imported wrong jamica: {jamica_file} not under {src_root}")
    gpu_devs = [d for d in jax.devices() if d.platform == "gpu"]
    if not gpu_devs:
        raise RuntimeError(f"No GPU device found: {jax.devices()}")

    x_data = np.load(str(spec["data_path"]))
    pcakeep = spec.get("pcakeep", 64)
    n_comp = int(x_data.shape[0] if pcakeep is None else min(int(pcakeep), x_data.shape[0]))
    n_samples = int(x_data.shape[1])
    num_models = int(spec["num_models"])
    n_mix = int(spec.get("num_mix_comps", 3))
    estep_mode = _parse_estep(str(spec.get("estep", "auto")))
    chunk_size = spec.get("chunk_size")

    # Spy on multi-model Pallas kernel entrypoints (tracing-time only; zero steady overhead).
    mm_pallas_calls = {"sll": 0, "est": 0}
    has_mm_pallas = hasattr(mm_mod, "pallas_mm_source_loglik") and hasattr(
        mm_mod, "pallas_mm_weighted_estep"
    )
    if hasattr(mm_mod, "pallas_mm_source_loglik"):
        orig_sll = mm_mod.pallas_mm_source_loglik

        def _spy_sll(*args: Any, **kwargs: Any) -> Any:
            mm_pallas_calls["sll"] += 1
            return orig_sll(*args, **kwargs)

        mm_mod.pallas_mm_source_loglik = _spy_sll  # type: ignore[assignment]

    if hasattr(mm_mod, "pallas_mm_weighted_estep"):
        orig_est = mm_mod.pallas_mm_weighted_estep

        def _spy_est(*args: Any, **kwargs: Any) -> Any:
            mm_pallas_calls["est"] += 1
            return orig_est(*args, **kwargs)

        mm_mod.pallas_mm_weighted_estep = _spy_est  # type: ignore[assignment]

    # Spy on post-fit compute_model_posteriors to separate EM-loop peak VRAM from
    # post-fit XLA posterior evaluation peak VRAM.
    peak_before_posteriors_list: list[int] = []
    if hasattr(mm_mod, "compute_model_posteriors"):
        orig_posteriors = mm_mod.compute_model_posteriors

        def _spy_posteriors(*args: Any, **kwargs: Any) -> Any:
            for a in args:
                if hasattr(a, "block_until_ready"):
                    a.block_until_ready()
            stats = gpu_devs[0].memory_stats() or {}
            peak_before_posteriors_list.append(int(stats.get("peak_bytes_in_use", 0)))
            return orig_posteriors(*args, **kwargs)

        mm_mod.compute_model_posteriors = _spy_posteriors  # type: ignore[assignment]

    cfg = AmicaConfig(
        num_models=num_models,
        num_mix_comps=n_mix,
        pcakeep=pcakeep,
        max_iter=int(spec["max_iter"]),
        dtype=dtype_str,
        do_newton=bool(spec.get("do_newton", True)),
        newt_start=int(spec.get("newt_start", 50)),
        do_reject=bool(spec.get("do_reject", False)),
        chunk_size=chunk_size,
        estep=estep_mode,
        use_min_dll=bool(spec.get("use_min_dll", False)),
        use_grad_norm=bool(spec.get("use_grad_norm", False)),
    )

    t0 = time.perf_counter()
    solver = Amica(cfg, random_state=int(spec.get("seed", 0)))
    res = solver.fit(x_data)
    jax.effects_barrier()
    wall_s = time.perf_counter() - t0

    mem_stats = gpu_devs[0].memory_stats() or {}
    peak_bytes = int(mem_stats.get("peak_bytes_in_use", 0))
    peak_before_posteriors = (
        peak_before_posteriors_list[0] if peak_before_posteriors_list else peak_bytes
    )

    eff_chunk = getattr(solver, "effective_chunk_size_", None)
    chunk_len = n_samples if eff_chunk is None else int(eff_chunk)
    dtype_size = 4 if dtype_str == "float32" else 8
    estep_dtype_size = 4 if dtype_str in ("float32", "mixed") else 8
    data_white_bytes = int(n_comp * n_samples * dtype_size)
    bytes_above_data = max(0, peak_bytes - data_white_bytes)
    estep_bytes_above_data = max(0, peak_before_posteriors - data_white_bytes)
    bps_above_data = bytes_above_data / max(1, chunk_len)
    estep_bps_above_data = estep_bytes_above_data / max(1, chunk_len)

    xla_bps = xla_formula_bps(n_comp, n_mix, num_models, estep_dtype_size)
    single_kernel_bps = single_model_kernel_formula_bps(n_comp, estep_dtype_size)

    it_times = np.asarray(res.iteration_times, dtype=np.float64)
    n_iter = int(res.n_iter)
    stopped_before_60 = n_iter <= 60
    steady_ms = None if stopped_before_60 else float(np.median(it_times[60:]) * 1000.0)

    ll_arr = np.asarray(res.log_likelihood, dtype=np.float64)
    final_ll = float(ll_arr[-1]) if ll_arr.size else float("nan")

    w_arr = np.asarray(res.unmixing_matrix_white_)
    gm_arr = np.asarray(res.gm_)
    post_arr = (
        np.asarray(res.model_posteriors_)
        if getattr(res, "model_posteriors_", None) is not None
        else None
    )

    save_prefix = spec.get("save_arrays_prefix")
    saved_paths: dict[str, str] = {}
    if save_prefix:
        prefix_path = Path(str(save_prefix))
        prefix_path.parent.mkdir(parents=True, exist_ok=True)
        w_path = f"{save_prefix}_W.npy"
        gm_path = f"{save_prefix}_gm.npy"
        np.save(w_path, w_arr)
        np.save(gm_path, gm_arr)
        saved_paths["W"] = w_path
        saved_paths["gm"] = gm_path
        if post_arr is not None:
            post_path = f"{save_prefix}_posteriors.npy"
            np.save(post_path, post_arr)
            saved_paths["model_posteriors"] = post_path

    record = {
        "status": "ok",
        "part": spec["part"],
        "round": spec.get("round"),
        "build": spec["build"],
        "label": spec.get("label"),
        "src_root": src_root,
        "jamica_file": str(jamica_file),
        "source_digest": digest,
        "source_py_files": n_py,
        "jax_devices": [str(d) for d in jax.devices()],
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "jamica_no_cache": os.environ.get("JAMICA_NO_CACHE", ""),
        "num_models": num_models,
        "num_mix_comps": n_mix,
        "n_components": n_comp,
        "n_samples": n_samples,
        "dtype": dtype_str,
        "estep": estep_mode,
        "chunk_size": chunk_size,
        "effective_chunk_size": eff_chunk,
        "chunk_len": chunk_len,
        "max_iter": int(spec["max_iter"]),
        "n_iter": n_iter,
        "converged": bool(res.converged),
        "stopped_before_iter_60": stopped_before_60,
        "final_ll": final_ll,
        "steady_ms_per_iter": round(steady_ms, 4) if steady_ms is not None else None,
        "wall_s": round(wall_s, 4),
        "has_mm_pallas_symbols": has_mm_pallas,
        "mm_pallas_sll_calls": mm_pallas_calls["sll"],
        "mm_pallas_est_calls": mm_pallas_calls["est"],
        "mm_pallas_dispatched": bool(mm_pallas_calls["sll"] > 0 and mm_pallas_calls["est"] > 0),
        "peak_bytes_in_use": peak_bytes,
        "peak_vram_gib": round(peak_bytes / (1024**3), 5),
        "peak_bytes_before_posteriors": peak_before_posteriors,
        "peak_vram_before_posteriors_gib": round(peak_before_posteriors / (1024**3), 5),
        "data_white_bytes": data_white_bytes,
        "bytes_per_sample_above_data": round(bps_above_data, 4),
        "estep_bytes_per_sample_above_data": round(estep_bps_above_data, 4),
        "xla_formula_bytes_per_sample": xla_bps,
        "single_model_kernel_formula_bytes_per_sample": single_kernel_bps,
        "measured_over_xla_formula": round(bps_above_data / xla_bps, 4),
        "measured_over_single_kernel_formula": round(bps_above_data / single_kernel_bps, 4),
        "estep_measured_over_xla_formula": round(estep_bps_above_data / xla_bps, 4),
        "estep_measured_over_single_kernel_formula": round(
            estep_bps_above_data / single_kernel_bps, 4
        ),
        "W_sha256": array_sha256(w_arr),
        "gm_sha256": array_sha256(gm_arr),
        "model_posteriors_sha256": array_sha256(post_arr) if post_arr is not None else None,
        "saved_paths": saved_paths,
    }
    print("RECORD_JSON:" + json.dumps(record), flush=True)


def run_child(spec: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Spawn a fresh subprocess for ``spec`` and capture its JSON record and ptxas warnings."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(spec["src_root"])
    env["JAMICA_NO_CACHE"] = "1"
    if spec.get("deterministic_ops"):
        cur = env.get("XLA_FLAGS", "")
        if "--xla_gpu_deterministic_ops=true" not in cur:
            env["XLA_FLAGS"] = (cur + " --xla_gpu_deterministic_ops=true").strip()

    proc = subprocess.run(
        [sys.executable, __file__, "--child", json.dumps(spec)],
        cwd=str(spec["src_root"]),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    ptxas_warns = find_ptxas_warnings(combined)

    if proc.returncode != 0:
        return (
            {
                "status": "error",
                "returncode": proc.returncode,
                "part": spec["part"],
                "round": spec.get("round"),
                "build": spec["build"],
                "num_models": spec.get("num_models"),
                "dtype": spec.get("dtype"),
                "estep": spec.get("estep"),
                "chunk_size": spec.get("chunk_size"),
                "stdout_tail": proc.stdout[-1500:],
                "stderr_tail": proc.stderr[-1500:],
            },
            ptxas_warns,
        )

    rec: dict[str, Any] | None = None
    for ln in proc.stdout.splitlines():
        if ln.startswith("RECORD_JSON:"):
            rec = json.loads(ln[len("RECORD_JSON:") :])
            break
    if rec is None:
        return (
            {
                "status": "error",
                "returncode": proc.returncode,
                "part": spec["part"],
                "build": spec["build"],
                "error": "missing RECORD_JSON marker",
                "stdout_tail": proc.stdout[-1500:],
                "stderr_tail": proc.stderr[-1500:],
            },
            ptxas_warns,
        )
    return rec, ptxas_warns


def parse_junit_xml(xml_path: Path) -> dict[str, Any]:
    """Parse pytest JUnit XML summary counts and multi-model kernel test breakdown."""
    if not xml_path.is_file():
        return {}
    tree = ET.parse(xml_path)
    root = tree.getroot()
    ts = root if root.tag == "testsuite" else root.find("testsuite")
    if ts is None:
        return {}

    mm_counts = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    failed_ids: list[str] = []
    for tc in ts.findall("testcase"):
        cn = tc.attrib.get("classname", "")
        name = tc.attrib.get("name", "")
        full_id = f"{cn}::{name}"
        is_mm = "mm" in name and "pallas" in cn
        if is_mm:
            mm_counts["total"] += 1
        if tc.find("failure") is not None:
            failed_ids.append(full_id)
            if is_mm:
                mm_counts["failed"] += 1
        elif tc.find("error") is not None:
            failed_ids.append(full_id)
            if is_mm:
                mm_counts["errors"] += 1
        elif tc.find("skipped") is not None:
            if is_mm:
                mm_counts["skipped"] += 1
        else:
            if is_mm:
                mm_counts["passed"] += 1

    return {
        "tests": int(ts.attrib.get("tests", 0)),
        "failures": int(ts.attrib.get("failures", 0)),
        "errors": int(ts.attrib.get("errors", 0)),
        "skipped": int(ts.attrib.get("skipped", 0)),
        "failed_ids": sorted(failed_ids),
        "multimodel_kernel_counts": mm_counts,
    }


def run_pytest_suite(
    *,
    src_root: str,
    pytest_args: list[str],
    log_path: Path,
    xml_path: Path,
    label: str,
) -> dict[str, Any]:
    """Run pytest in an isolated subprocess pinned to ``src_root``."""
    env = os.environ.copy()
    env["PYTHONPATH"] = src_root
    env["JAMICA_NO_CACHE"] = "1"

    probe = subprocess.run(
        [sys.executable, "-c", "import jamica; print(jamica.__file__)"],
        cwd=src_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    jamica_file = probe.stdout.strip().splitlines()[-1] if probe.stdout.strip() else ""
    if probe.returncode != 0 or not Path(jamica_file).resolve().is_relative_to(
        Path(src_root).resolve()
    ):
        raise RuntimeError(
            f"Provenance check failed for {label}: rc={probe.returncode}, file={jamica_file!r}"
        )

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", *pytest_args, f"--junitxml={xml_path}"],
        cwd=src_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    wall_s = time.perf_counter() - t0
    combined = proc.stdout + "\n--- STDERR ---\n" + proc.stderr
    log_path.write_text(combined, encoding="utf-8")

    summary_line = ""
    for ln in reversed(proc.stdout.splitlines()):
        s = ln.strip()
        if any(tok in s for tok in (" passed", " failed", " skipped", " error")) and " in " in s:
            summary_line = s
            break

    return {
        "label": label,
        "src_root": src_root,
        "jamica_file": jamica_file,
        "returncode": proc.returncode,
        "wall_s": round(wall_s, 2),
        "summary_line": summary_line,
        "ptxas_warnings": find_ptxas_warnings(combined),
        "parsed_results": parse_junit_xml(xml_path),
        "log_file": str(log_path),
        "junit_xml": str(xml_path),
    }


def build_run_matrix(
    *,
    builds: dict[str, dict[str, Any]],
    parts: list[str],
    rounds: int,
    quick: bool,
    max_iter_override: int | None,
    data_path: str | None,
    dtypes: tuple[str, ...],
) -> dict[str, list[dict[str, Any]]]:
    """Construct the ordered execution matrix for all selected parts."""
    matrix: dict[str, list[dict[str, Any]]] = {p: [] for p in parts}
    models = (2,) if quick else DEFAULT_MODELS
    two_way: list[tuple[int, tuple[str, str]]] = [(1, ("main", "branch"))]
    if rounds == 2:
        two_way.append((2, ("branch", "main")))

    if "A" in parts:
        # A1 1-iter correctness check (branch auto vs branch fused, deterministic).
        for m in models:
            for dt in dtypes:
                for estep in ("auto", "fused"):
                    matrix["A"].append(
                        {
                            "part": "A1_1iter_kernel_check",
                            "round": 1,
                            "build": "branch",
                            "src_root": builds["branch"]["src_root"],
                            "label": builds["branch"]["label"],
                            "data_path": data_path,
                            "num_models": m,
                            "dtype": dt,
                            "estep": estep,
                            "chunk_size": DEFAULT_CHUNK_SIZE,
                            "max_iter": 1,
                            "do_newton": False,
                            "deterministic_ops": True,
                        }
                    )
        # A1 50-iter kernel vs XLA trajectory check.
        max_iter_a = max_iter_override if max_iter_override is not None else (10 if quick else 50)
        for m in models:
            for dt in dtypes:
                for estep in ("auto", "fused"):
                    matrix["A"].append(
                        {
                            "part": "A1_kernel_vs_xla",
                            "round": 1,
                            "build": "branch",
                            "src_root": builds["branch"]["src_root"],
                            "label": builds["branch"]["label"],
                            "data_path": data_path,
                            "num_models": m,
                            "dtype": dt,
                            "estep": estep,
                            "chunk_size": DEFAULT_CHUNK_SIZE,
                            "max_iter": max_iter_a,
                            "do_newton": True,
                            "newt_start": min(50, max_iter_a),
                            "deterministic_ops": False,
                        }
                    )
        # A2 fused bit-identity check (main vs branch, alternating r1/r2, deterministic).
        for rnd, order in two_way:
            for m in models:
                for dt in dtypes:
                    for bname in order:
                        matrix["A"].append(
                            {
                                "part": "A2_fused_bit_identity",
                                "round": rnd,
                                "build": bname,
                                "src_root": builds[bname]["src_root"],
                                "label": builds[bname]["label"],
                                "data_path": data_path,
                                "num_models": m,
                                "dtype": dt,
                                "estep": "fused",
                                "chunk_size": DEFAULT_CHUNK_SIZE,
                                "max_iter": max_iter_a,
                                "do_newton": True,
                                "newt_start": min(50, max_iter_a),
                                "deterministic_ops": True,
                            }
                        )

    if "B" in parts:
        max_iter_b = max_iter_override if max_iter_override is not None else (80 if quick else 200)
        for rnd, order in two_way:
            for m in models:
                for dt in dtypes:
                    for bname in order:
                        matrix["B"].append(
                            {
                                "part": "B_speed",
                                "round": rnd,
                                "build": bname,
                                "src_root": builds[bname]["src_root"],
                                "label": builds[bname]["label"],
                                "data_path": data_path,
                                "num_models": m,
                                "dtype": dt,
                                "estep": "auto",
                                "chunk_size": DEFAULT_CHUNK_SIZE,
                                "max_iter": max_iter_b,
                                "do_newton": True,
                                "newt_start": min(50, max_iter_b),
                                "deterministic_ops": False,
                            }
                        )

    if "C" in parts:
        max_iter_c = max_iter_override if max_iter_override is not None else 5
        for m in models:
            for dt in dtypes:
                for cs in (None, DEFAULT_CHUNK_SIZE):
                    matrix["C"].append(
                        {
                            "part": "C_memory",
                            "round": 1,
                            "build": "branch",
                            "src_root": builds["branch"]["src_root"],
                            "label": builds["branch"]["label"],
                            "data_path": data_path,
                            "num_models": m,
                            "dtype": dt,
                            "estep": "auto",
                            "chunk_size": cs,
                            "max_iter": max_iter_c,
                            "do_newton": False,
                            "deterministic_ops": False,
                        }
                    )

    if "D" in parts:
        if quick:
            matrix["D"] = [
                {
                    "part": "D",
                    "name": "branch_targeted_mm_gpu",
                    "build": "branch",
                    "pytest_args": [
                        "--backend=gpu",
                        "-q",
                        "-k",
                        TARGETED_MM_GPU_TEST_EXPR,
                    ],
                }
            ]
        else:
            matrix["D"] = [
                {
                    "part": "D",
                    "name": "branch_full_gpu",
                    "build": "branch",
                    "pytest_args": ["--backend=gpu", "-q"],
                },
                {
                    "part": "D",
                    "name": "main_full_gpu",
                    "build": "main",
                    "pytest_args": ["--backend=gpu", "-q"],
                },
            ]

    return matrix


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    ap = argparse.ArgumentParser(
        description="Paired GPU validation driver for multi-model Pallas/Triton E-step (Task 3)."
    )
    ap.add_argument(
        "--build",
        action="append",
        metavar="NAME=PATH",
        help="Staged jamica source tree (repeatable; requires main=... and branch=...).",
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
        help="Path to EEG .npy file (required when parts A, B, or C are selected).",
    )
    ap.add_argument(
        "--parts",
        type=str,
        default=",".join(VALID_PARTS),
        help="Comma-separated parts to execute (subset of A,B,C,D; default: A,B,C,D).",
    )
    ap.add_argument(
        "--rounds",
        type=int,
        choices=(1, 2),
        default=2,
        help="Number of rounds (2 = alternating r1/r2 order; default: 2).",
    )
    ap.add_argument(
        "--include-mixed",
        action="store_true",
        help="Also include dtype='mixed' alongside float64 and float32 in Parts A-C.",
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


def _compare_pair_arrays(a_rec: dict[str, Any], b_rec: dict[str, Any]) -> dict[str, Any]:
    """Compare saved W, gm, and model_posteriors arrays between two runs."""
    w_a = np.load(a_rec["saved_paths"]["W"])
    w_b = np.load(b_rec["saved_paths"]["W"])
    gm_a = np.load(a_rec["saved_paths"]["gm"])
    gm_b = np.load(b_rec["saved_paths"]["gm"])
    p_a = np.load(a_rec["saved_paths"]["model_posteriors"])
    p_b = np.load(b_rec["saved_paths"]["model_posteriors"])
    return {
        "max_abs_W_diff": float(np.max(np.abs(w_a - w_b))),
        "max_abs_W_diff_per_model": [
            float(np.max(np.abs(w_a[m] - w_b[m]))) for m in range(w_a.shape[0])
        ],
        "max_abs_W_ref": float(np.max(np.abs(w_b))),
        "max_abs_gm_diff": float(np.max(np.abs(gm_a - gm_b))),
        "max_abs_model_posterior_diff": float(np.max(np.abs(p_a - p_b))),
        "abs_final_ll_diff": abs(float(a_rec["final_ll"]) - float(b_rec["final_ll"])),
    }


def main(argv: list[str] | None = None) -> None:
    """Entry point for the Task 3 GPU validation driver."""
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

    dtypes = (*DEFAULT_DTYPES, "mixed") if args.include_mixed else DEFAULT_DTYPES
    out_dir_str = str(Path(args.out).expanduser().resolve()) if args.out is not None else None
    matrix = build_run_matrix(
        builds=builds,
        parts=parts,
        rounds=args.rounds,
        quick=args.quick,
        max_iter_override=args.max_iter,
        data_path=data_path_resolved,
        dtypes=dtypes,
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
            "include_mixed": bool(args.include_mixed),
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
    arrays_dir = out_dir / "part_a_arrays"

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
        "include_mixed": bool(args.include_mixed),
        "max_iter_override": args.max_iter,
        "data_path": data_path_resolved,
        "builds": builds,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    all_ptxas_warnings: list[dict[str, Any]] = []
    failed_runs: list[dict[str, Any]] = []
    all_fit_runs: list[dict[str, Any]] = []

    def _exec_spec(spec: dict[str, Any]) -> dict[str, Any]:
        tag = (
            f"{spec['part']}/r{spec.get('round')}/{spec['build']}/M{spec['num_models']}"
            f"/{spec['dtype']}/estep={spec['estep']}/cs={spec['chunk_size']}"
        )
        print(
            f"[RUN] {tag} max_iter={spec['max_iter']} det={spec.get('deterministic_ops')}",
            flush=True,
        )
        rec, warns = run_child(spec)
        if warns:
            all_ptxas_warnings.append({"tag": tag, "warnings": warns})
        if rec.get("status") != "ok":
            failed_runs.append(rec)
            print(f"  -> FAILED: {rec}", flush=True)
        else:
            print(
                f"  -> n_iter={rec['n_iter']} final_ll={rec['final_ll']:.8f} "
                f"steady_ms={rec['steady_ms_per_iter']} mm_pallas={rec['mm_pallas_dispatched']} "
                f"peak_gib={rec['peak_vram_gib']} "
                f"before_post_gib={rec['peak_vram_before_posteriors_gib']} "
                f"W_sha={rec['W_sha256'][:12]} ptxas_warn={len(warns)}",
                flush=True,
            )
        all_fit_runs.append(rec)
        return rec

    part_a1_1iter_comparisons: list[dict[str, Any]] = []
    part_a1_comparisons: list[dict[str, Any]] = []
    part_a2_bit_identity: list[dict[str, Any]] = []
    part_b_ratios: list[dict[str, Any]] = []
    part_c_table: list[dict[str, Any]] = []
    part_d_results: dict[str, dict[str, Any]] = {}

    if "A" in parts:
        arrays_dir.mkdir(parents=True, exist_ok=True)
        a_recs: dict[tuple[Any, ...], dict[str, Any]] = {}
        for spec in matrix["A"]:
            spec_run = dict(spec)
            if spec["part"] in ("A1_1iter_kernel_check", "A1_kernel_vs_xla"):
                spec_run["save_arrays_prefix"] = str(
                    arrays_dir
                    / f"{spec['part']}_M{spec['num_models']}_{spec['dtype']}_{spec['estep']}"
                )
            rec = _exec_spec(spec_run)
            key = (
                spec["part"],
                spec["round"],
                spec["build"],
                spec["num_models"],
                spec["dtype"],
                spec["estep"],
            )
            a_recs[key] = rec

        # Evaluate A1 1-iter criteria.
        models_a = sorted({s["num_models"] for s in matrix["A"]})
        for m in models_a:
            f64_auto = a_recs.get(("A1_1iter_kernel_check", 1, "branch", m, "float64", "auto"))
            f64_fused = a_recs.get(("A1_1iter_kernel_check", 1, "branch", m, "float64", "fused"))
            if (
                f64_auto
                and f64_fused
                and f64_auto.get("status") == "ok"
                and f64_fused.get("status") == "ok"
            ):
                diff64 = _compare_pair_arrays(f64_auto, f64_fused)
                thresh64 = 1e-10 * diff64["max_abs_W_ref"]
                part_a1_1iter_comparisons.append(
                    {
                        "num_models": m,
                        "dtype": "float64",
                        "passed": diff64["max_abs_W_diff"] <= thresh64,
                        "threshold": thresh64,
                        **diff64,
                    }
                )
            for low_dt in [d for d in dtypes if d != "float64"]:
                lo_auto = a_recs.get(("A1_1iter_kernel_check", 1, "branch", m, low_dt, "auto"))
                lo_fused = a_recs.get(("A1_1iter_kernel_check", 1, "branch", m, low_dt, "fused"))
                if (
                    lo_auto
                    and lo_fused
                    and f64_fused
                    and lo_auto.get("status") == "ok"
                    and lo_fused.get("status") == "ok"
                    and f64_fused.get("status") == "ok"
                ):
                    err_k = _compare_pair_arrays(lo_auto, f64_fused)["max_abs_W_diff"]
                    err_x = _compare_pair_arrays(lo_fused, f64_fused)["max_abs_W_diff"]
                    part_a1_1iter_comparisons.append(
                        {
                            "num_models": m,
                            "dtype": low_dt,
                            "passed": err_k <= 2.0 * max(err_x, 1e-12),
                            "err_kernel": err_k,
                            "err_xla": err_x,
                            "err_ratio_kernel_over_xla": err_k / err_x if err_x > 0 else 1.0,
                        }
                    )
            for dt in dtypes:
                k50 = a_recs.get(("A1_kernel_vs_xla", 1, "branch", m, dt, "auto"))
                x50 = a_recs.get(("A1_kernel_vs_xla", 1, "branch", m, dt, "fused"))
                if k50 and x50 and k50.get("status") == "ok" and x50.get("status") == "ok":
                    part_a1_comparisons.append(
                        {"num_models": m, "dtype": dt, **_compare_pair_arrays(k50, x50)}
                    )
            for rnd in range(1, args.rounds + 1):
                for dt in dtypes:
                    mr = a_recs.get(("A2_fused_bit_identity", rnd, "main", m, dt, "fused"))
                    br = a_recs.get(("A2_fused_bit_identity", rnd, "branch", m, dt, "fused"))
                    if mr and br and mr.get("status") == "ok" and br.get("status") == "ok":
                        part_a2_bit_identity.append(
                            {
                                "round": rnd,
                                "num_models": m,
                                "dtype": dt,
                                "status": "ok",
                                "bit_identical_W": mr["W_sha256"] == br["W_sha256"],
                                "main_W_sha256": mr["W_sha256"],
                                "branch_W_sha256": br["W_sha256"],
                                "abs_final_ll_diff": abs(
                                    float(mr["final_ll"]) - float(br["final_ll"])
                                ),
                            }
                        )

        (out_dir / "part_a_correctness.json").write_text(
            json.dumps(
                {
                    "a1_1iter": part_a1_1iter_comparisons,
                    "a1_multi_iter": part_a1_comparisons,
                    "a2_bit_identity": part_a2_bit_identity,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if "B" in parts:
        b_recs: dict[tuple[Any, ...], dict[str, Any]] = {}
        for spec in matrix["B"]:
            rec = _exec_spec(spec)
            b_recs[(spec["round"], spec["build"], spec["num_models"], spec["dtype"])] = rec

        models_b = sorted({s["num_models"] for s in matrix["B"]})
        for rnd in range(1, args.rounds + 1):
            for m in models_b:
                for dt in dtypes:
                    mr = b_recs.get((rnd, "main", m, dt))
                    br = b_recs.get((rnd, "branch", m, dt))
                    if mr and br and mr.get("status") == "ok" and br.get("status") == "ok":
                        m_ms = mr["steady_ms_per_iter"]
                        b_ms = br["steady_ms_per_iter"]
                        ratio = round(b_ms / m_ms, 4) if (m_ms and b_ms) else None
                        speedup = round(m_ms / b_ms, 4) if (m_ms and b_ms) else None
                        part_b_ratios.append(
                            {
                                "round": rnd,
                                "num_models": m,
                                "dtype": dt,
                                "main_steady_ms_per_iter": m_ms,
                                "branch_steady_ms_per_iter": b_ms,
                                "branch_over_main_ratio": ratio,
                                "speedup_main_over_branch": speedup,
                                "branch_kernel_dispatched": br["mm_pallas_dispatched"],
                            }
                        )
        (out_dir / "part_b_speed.json").write_text(
            json.dumps({"ratios": part_b_ratios}, indent=2), encoding="utf-8"
        )

    if "C" in parts:
        for spec in matrix["C"]:
            rec = _exec_spec(spec)
            if rec.get("status") == "ok":
                part_c_table.append(
                    {
                        "num_models": rec["num_models"],
                        "dtype": rec["dtype"],
                        "chunk_size_requested": rec["chunk_size"],
                        "effective_chunk_size": rec["effective_chunk_size"],
                        "mm_pallas_dispatched": rec["mm_pallas_dispatched"],
                        "peak_vram_gib": rec["peak_vram_gib"],
                        "peak_vram_before_posteriors_gib": rec["peak_vram_before_posteriors_gib"],
                        "measured_over_xla_formula": rec["measured_over_xla_formula"],
                        "estep_measured_over_xla_formula": rec["estep_measured_over_xla_formula"],
                    }
                )
        (out_dir / "part_c_memory.json").write_text(
            json.dumps({"memory_table": part_c_table}, indent=2), encoding="utf-8"
        )

    if "D" in parts:
        for item in matrix["D"]:
            bname = item["build"]
            res_p = run_pytest_suite(
                src_root=builds[bname]["src_root"],
                pytest_args=item["pytest_args"],
                log_path=out_dir / f"pytest_{item['name']}.log",
                xml_path=out_dir / f"pytest_{item['name']}.xml",
                label=item["name"],
            )
            part_d_results[item["name"]] = res_p
            if res_p["ptxas_warnings"]:
                all_ptxas_warnings.append(
                    {"tag": f"D_{item['name']}", "warnings": res_p["ptxas_warnings"]}
                )
        (out_dir / "part_d_pytest.json").write_text(
            json.dumps(part_d_results, indent=2), encoding="utf-8"
        )

    # Evaluate pass criteria across selected parts.
    dispatch_violations = [
        r
        for r in all_fit_runs
        if r.get("status") == "ok"
        and bool(r.get("mm_pallas_dispatched"))
        != (r.get("build") == "branch" and r.get("estep") == "auto")
    ]
    a1_passed = (not part_a1_1iter_comparisons) or all(
        c["passed"] for c in part_a1_1iter_comparisons
    )
    a2_passed = (not part_a2_bit_identity) or all(
        c["bit_identical_W"] for c in part_a2_bit_identity
    )
    ptxas_passed = len(all_ptxas_warnings) == 0
    dispatch_passed = len(dispatch_violations) == 0 and len(failed_runs) == 0
    pytest_passed = all(v["returncode"] == 0 for v in part_d_results.values())

    all_passed = a1_passed and a2_passed and ptxas_passed and dispatch_passed and pytest_passed
    summary = {
        "all_criteria_passed": all_passed,
        "a1_passed": a1_passed,
        "a2_passed": a2_passed,
        "dispatch_passed": dispatch_passed,
        "ptxas_warning_count": len(all_ptxas_warnings),
        "failed_run_count": len(failed_runs),
        "part_a1_1iter_comparisons": part_a1_1iter_comparisons,
        "part_a1_comparisons": part_a1_comparisons,
        "part_a2_bit_identity": part_a2_bit_identity,
        "part_b_ratios": part_b_ratios,
        "part_c_memory_table": part_c_table,
        "part_d_pytest": {
            k: {"returncode": v["returncode"], "summary_line": v["summary_line"]}
            for k, v in part_d_results.items()
        },
    }
    (out_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    if not ptxas_passed:
        print("ERROR: ptxas warnings detected!", file=sys.stderr)
        sys.exit(2)
    if not all_passed:
        print("ERROR: validation criteria failed; see validation_summary.json", file=sys.stderr)
        sys.exit(1)
    print("ALL SELECTED PARTS AND CRITERIA PASSED WITH 0 PTXAS WARNINGS.", flush=True)


if __name__ == "__main__":
    main()
