"""Paired GPU validation driver for mixed-precision IEEE float32 matmul accuracy (Task 1).

Compares two staged jamica source trees (``main`` and ``branch``) across four parts:

- Part A: Real EEG dataset (``pcakeep=64``, ``max_iter=1000``, default stopping) across
  ``dtype`` in ``{"float64", "mixed"}`` and ``chunk_size`` in ``{4096, 207757, None, "auto"}``.
- Part B: Synthetic ``6 x 5000`` Laplace mixture with 1-ULP float32 perturbations across
  ``estep`` in ``{"auto", "fused"}`` (``dtype="mixed"``, ``max_iter=2000``, ``chunk_size=None``).
- Part C: GPU pytest verification — targeted TF32 regression tests on ``main`` (expected to
  fail before the fix) and ``branch``, plus the full ``pytest --backend=gpu -m gpu`` suite
  on ``branch``.
- Part D: ``dtype="float32"`` invariance check — deterministic ``W`` SHA-256 bit-identity
  under ``--xla_gpu_deterministic_ops=true`` (``toy`` and real EEG, ``M in {1, 2}``), plus
  throughput and VRAM parity on a 1000-iteration real EEG fit.

Validation guarantees:
- Fresh Python subprocess per run with ``PYTHONPATH`` and ``cwd`` pinned to the staged tree.
- Alternating ``r1`` (``main -> branch``) and ``r2`` (``branch -> main``) execution order.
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
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np

EstepMode = Literal["auto", "fused", "classic"]
ChunkSizeSpec = int | Literal["auto"] | None

VALID_PARTS: tuple[str, ...] = ("A", "B", "C", "D")
DATA_REQUIRED_PARTS: frozenset[str] = frozenset({"A", "D"})
REQUIRED_BUILDS: tuple[str, ...] = ("main", "branch")
TARGETED_K_EXPR = (
    "test_mixed_estep_matmuls_preserve_ieee_float32_precision or "
    "test_gpu_mixed_fit_avoids_tf32_early_minlrate_stop"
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


def make_toy_base() -> np.ndarray:
    """Generate the deterministic 6 x 5000 Laplace synthetic mixture."""
    rng = np.random.default_rng(3)
    return rng.standard_normal((6, 6)) @ rng.laplace(size=(6, 5000))


def make_toy_shifted(mode: str) -> np.ndarray:
    """Apply a deterministic 1-ULP float32 perturbation to the toy mixture."""
    x_base = make_toy_base()
    if mode == "unshifted":
        return x_base
    seed = int(mode.split("_")[-1])
    signs = np.random.default_rng(seed).choice(np.array([-1.0, 1.0]), size=x_base.shape)
    return x_base * (1.0 + signs * (2.0**-24))


def _parse_estep(value: str) -> EstepMode:
    if value == "auto":
        return "auto"
    if value == "fused":
        return "fused"
    if value == "classic":
        return "classic"
    raise ValueError(f"Invalid estep mode: {value!r}")


def _parse_chunk_size(cs_str: str) -> ChunkSizeSpec:
    if cs_str == "None":
        return None
    if cs_str == "auto":
        return "auto"
    return int(cs_str)


def child_run(spec_json: str) -> None:
    """Execute one isolated GPU benchmark run inside a fresh subprocess."""
    spec: dict[str, Any] = json.loads(spec_json)
    src_root = str(spec["src_root"])

    import jamica
    from jamica.backend import jax

    digest, n_py = compute_tree_digest(src_root)
    jamica_file = Path(jamica.__file__).resolve()
    if not jamica_file.is_relative_to(Path(src_root).resolve()):
        raise RuntimeError(f"Imported wrong jamica: {jamica_file} not under {src_root}")
    gpu_devs = [d for d in jax.devices() if d.platform == "gpu"]
    if not gpu_devs:
        raise RuntimeError(f"No GPU device found: {jax.devices()}")

    kind = str(spec["kind"])
    if kind == "eeg":
        x_data = np.load(str(spec["data_path"]))
        cs = _parse_chunk_size(str(spec["chunk_size"]))
        cfg = jamica.AmicaConfig(
            num_models=int(spec.get("num_models", 1)),
            num_mix_comps=3,
            pcakeep=64,
            max_iter=int(spec["max_iter"]),
            do_newton=True,
            newt_start=50,
            use_min_dll=bool(spec.get("use_min_dll", True)),
            use_grad_norm=bool(spec.get("use_grad_norm", True)),
            fix_init=True,
            dtype=str(spec["dtype"]),
            chunk_size=cs,
            estep=_parse_estep(str(spec.get("estep", "auto"))),
        )
        t0 = time.perf_counter()
        solver = jamica.Amica(cfg, random_state=42)
        res = solver.fit(x_data)
        wall_s = time.perf_counter() - t0
    elif kind == "toy_shift":
        x_data = make_toy_shifted(str(spec["shift_mode"]))
        cfg = jamica.AmicaConfig(
            max_iter=int(spec["max_iter"]),
            chunk_size=None,
            dtype="mixed",
            estep=_parse_estep(str(spec["estep"])),
        )
        t0 = time.perf_counter()
        solver = jamica.Amica(cfg, random_state=0)
        res = solver.fit(x_data)
        wall_s = time.perf_counter() - t0
    elif kind == "f32_det":
        if spec["dataset"] == "toy":
            x_data = make_toy_base()
            pcakeep: int | None = None
        else:
            x_data = np.load(str(spec["data_path"]))
            pcakeep = 64
        cfg = jamica.AmicaConfig(
            num_models=int(spec["num_models"]),
            num_mix_comps=3,
            pcakeep=pcakeep,
            max_iter=int(spec["max_iter"]),
            do_newton=True,
            newt_start=50,
            use_min_dll=False,
            use_grad_norm=False,
            fix_init=True,
            dtype="float32",
            chunk_size=None,
            estep="auto",
        )
        t0 = time.perf_counter()
        solver = jamica.Amica(cfg, random_state=42)
        res = solver.fit(x_data)
        wall_s = time.perf_counter() - t0
    else:
        raise ValueError(f"Unknown child run kind: {kind!r}")

    mem_stats = gpu_devs[0].memory_stats() or {}
    peak_bytes = int(mem_stats.get("peak_bytes_in_use", 0))
    peak_gib = peak_bytes / (1024.0**3)

    ll = np.asarray(res.log_likelihood, dtype=np.float64)
    diffs = np.diff(ll) if ll.size > 1 else np.array([], dtype=np.float64)
    newt_idx = cfg.newt_start - 1
    n_decs = int(np.sum(diffs < 0.0))
    n_decs_pre = int(np.sum(diffs[:newt_idx] < 0.0))
    n_decs_newt = int(np.sum(diffs[newt_idx:] < 0.0))

    it = np.asarray(res.iteration_times, dtype=np.float64)
    if it.size > 60:
        steady_ms: float | None = round(float(np.median(it[60:]) * 1000.0), 4)
    elif it.size > 1:
        steady_ms = round(float(np.median(it[1:]) * 1000.0), 4)
    else:
        steady_ms = None
    pre_ms: float | None = round(float(np.median(it[5:45]) * 1000.0), 4) if it.size > 45 else None

    w_bytes = np.ascontiguousarray(res.unmixing_matrix_white_).tobytes()
    w_sha256 = hashlib.sha256(w_bytes).hexdigest()

    rec: dict[str, Any] = {
        **{k: v for k, v in spec.items() if k not in ("src_root", "data_path")},
        "status": "ok",
        "returncode": 0,
        "jamica_file": str(jamica_file),
        "source_digest": digest,
        "source_py_files": n_py,
        "jax_version": jax.__version__,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "jamica_no_cache": os.environ.get("JAMICA_NO_CACHE", ""),
        "effective_chunk_size": getattr(solver, "effective_chunk_size_", None),
        "n_iter": int(res.n_iter),
        "converged": bool(res.converged),
        "n_ll_decreases": n_decs,
        "n_ll_decreases_pre_newton": n_decs_pre,
        "n_ll_decreases_newton": n_decs_newt,
        "final_ll": float(ll[-1]),
        "steady_ms_per_iter": steady_ms,
        "pre_newton_ms_per_iter": pre_ms,
        "wall_s": round(wall_s, 4),
        "peak_bytes_in_use": peak_bytes,
        "peak_vram_gib": round(peak_gib, 5),
        "w_sha256": w_sha256,
    }
    print("RECORD_JSON:" + json.dumps(rec))


def invoke_child(spec: dict[str, Any], extra_xla_flag: str = "") -> dict[str, Any]:
    """Launch a fresh subprocess for one run and collect its JSON record and ptxas warnings."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(spec["src_root"])
    env["JAMICA_NO_CACHE"] = "1"
    if extra_xla_flag:
        cur = env.get("XLA_FLAGS", "")
        env["XLA_FLAGS"] = (cur + " " + extra_xla_flag).strip()
    p = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--child", json.dumps(spec)],
        cwd=str(spec["src_root"]),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    stdout_text = p.stdout or ""
    stderr_text = p.stderr or ""
    ptxas_warns = find_ptxas_warnings(stderr_text + "\n" + stdout_text)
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
            "stderr_tail_40": stderr_text.splitlines()[-40:],
            "stdout_tail_20": stdout_text.splitlines()[-20:],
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
        f"rc={p.returncode}\n"
        f"ptxas_warnings={len(ptxas_warns)}\n"
    )
    log_path.write_text(
        header + "\n--- STDOUT ---\n" + p.stdout + "\n--- STDERR ---\n" + p.stderr,
        encoding="utf-8",
    )
    summary = ""
    for ln in reversed(p.stdout.splitlines()):
        if re.search(r"\b(passed|failed|skipped|error)\b", ln):
            summary = ln.strip()
            break
    per_test = [
        ln.strip()
        for ln in p.stdout.splitlines()
        if ("PASSED" in ln or "FAILED" in ln or "SKIPPED" in ln) and "::" in ln
    ]
    return {
        "returncode": p.returncode,
        "expected_fail": expected_fail,
        "summary": summary,
        "per_test": per_test,
        "jamica_file": jamica_file,
        "label": label,
        "source_digest": digest,
        "ptxas_warnings": ptxas_warns,
        "log_file": str(log_path),
    }


def _round_orders(rounds: int) -> list[tuple[str, list[str]]]:
    all_orders = [("r1", ["main", "branch"]), ("r2", ["branch", "main"])]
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
    orders = _round_orders(rounds)
    matrix: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": [], "D_det": [], "D_eeg": []}

    if "A" in parts:
        chunk_sizes = ("4096", "auto") if quick else ("4096", "207757", "None", "auto")
        max_iter_a = max_iter_override if max_iter_override is not None else (80 if quick else 1000)
        for round_tag, order in orders:
            for dtype in ("float64", "mixed"):
                for cs_str in chunk_sizes:
                    for bname in order:
                        matrix["A"].append(
                            {
                                "part": "A",
                                "kind": "eeg",
                                "round": round_tag,
                                "build": bname,
                                "src_root": builds[bname]["src_root"],
                                "label": builds[bname]["label"],
                                "data_path": data_path,
                                "dtype": dtype,
                                "chunk_size": cs_str,
                                "max_iter": max_iter_a,
                                "use_min_dll": True,
                                "use_grad_norm": True,
                                "estep": "auto",
                            }
                        )

    if "B" in parts:
        esteps = ("auto",) if quick else ("auto", "fused")
        shifts = (
            ("unshifted", "f32_seed_100")
            if quick
            else ("unshifted", "f32_seed_100", "f32_seed_101", "f32_seed_102")
        )
        max_iter_b = max_iter_override if max_iter_override is not None else (80 if quick else 2000)
        for round_tag, order in orders:
            for estep in esteps:
                for shift_mode in shifts:
                    for bname in order:
                        matrix["B"].append(
                            {
                                "part": "B",
                                "kind": "toy_shift",
                                "round": round_tag,
                                "build": bname,
                                "src_root": builds[bname]["src_root"],
                                "label": builds[bname]["label"],
                                "estep": estep,
                                "shift_mode": shift_mode,
                                "max_iter": max_iter_b,
                            }
                        )

    if "C" in parts:
        matrix["C"] = [
            {
                "part": "C",
                "name": "targeted_main",
                "build": "main",
                "expected_fail": True,
                "pytest_args": [
                    "--backend=gpu",
                    "-v",
                    "-k",
                    TARGETED_K_EXPR,
                    "tests/test_accumulators.py",
                ],
            },
            {
                "part": "C",
                "name": "targeted_branch",
                "build": "branch",
                "expected_fail": False,
                "pytest_args": [
                    "--backend=gpu",
                    "-v",
                    "-k",
                    TARGETED_K_EXPR,
                    "tests/test_accumulators.py",
                ],
            },
        ]
        if not quick:
            matrix["C"].append(
                {
                    "part": "C",
                    "name": "full_gpu_branch",
                    "build": "branch",
                    "expected_fail": False,
                    "pytest_args": ["--backend=gpu", "-m", "gpu", "-v"],
                }
            )

    if "D" in parts:
        max_iter_det = (
            max_iter_override if max_iter_override is not None else (20 if quick else 200)
        )
        max_iter_eeg = (
            max_iter_override if max_iter_override is not None else (80 if quick else 1000)
        )
        models = (1,) if quick else (1, 2)
        for round_tag, order in orders:
            for ds in ("toy", "eeg"):
                for m in models:
                    for bname in order:
                        matrix["D_det"].append(
                            {
                                "part": "D_det",
                                "kind": "f32_det",
                                "round": round_tag,
                                "build": bname,
                                "src_root": builds[bname]["src_root"],
                                "label": builds[bname]["label"],
                                "data_path": data_path if ds == "eeg" else None,
                                "dataset": ds,
                                "num_models": m,
                                "max_iter": max_iter_det,
                                "extra_xla_flag": "--xla_gpu_deterministic_ops=true",
                            }
                        )
        for round_tag, order in orders:
            for bname in order:
                matrix["D_eeg"].append(
                    {
                        "part": "D_eeg",
                        "kind": "eeg",
                        "round": round_tag,
                        "build": bname,
                        "src_root": builds[bname]["src_root"],
                        "label": builds[bname]["label"],
                        "data_path": data_path,
                        "dtype": "float32",
                        "chunk_size": "None",
                        "max_iter": max_iter_eeg,
                        "use_min_dll": True,
                        "use_grad_norm": True,
                        "estep": "auto",
                    }
                )

    return matrix


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    ap = argparse.ArgumentParser(
        description=(
            "Paired GPU validation driver for mixed-precision IEEE float32 matmul accuracy "
            "(Task 1)."
        )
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
        help="Path to EEG .npy file (required when parts A or D are selected).",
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
        help="Number of rounds (2 = alternating r1 main->branch, r2 branch->main; default: 2).",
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
    """Entry point for the Task 1 GPU validation driver."""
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
        builds = parse_build_specs(args.build, required=REQUIRED_BUILDS, allowed=REQUIRED_BUILDS)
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
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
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

    def _record_child(spec: dict[str, Any], extra_xla_flag: str = "") -> dict[str, Any]:
        rec = invoke_child(spec, extra_xla_flag=extra_xla_flag)
        label = f"{spec['part']}/{spec['round']}/{spec['build']}/{spec['kind']}"
        if rec.get("ptxas_warnings"):
            all_ptxas_warnings.append({"label": label, "warnings": rec["ptxas_warnings"]})
        if rec.get("status") != "ok":
            failed_runs.append(
                {"label": label, "returncode": rec.get("returncode"), "spec": spec["part"]}
            )
        return rec

    # ===== PART A: Real EEG =====
    if "A" in parts:
        print("\n=== PART A: Real EEG (pcakeep=64, default stopping) ===", flush=True)
        part_a: list[dict[str, Any]] = []
        for spec in matrix["A"]:
            rec = _record_child(spec)
            part_a.append(rec)
            if rec.get("status") == "ok":
                steady = rec["steady_ms_per_iter"]
                steady_s = f"{steady:6.3f}ms" if steady is not None else "   n/a"
                print(
                    f"[A {spec['round']}] {spec['dtype']:7s} cs={spec['chunk_size']:6s} "
                    f"(eff={rec['effective_chunk_size']!s:6s}) {spec['build']:6s}: "
                    f"n_iter={rec['n_iter']:4d} conv={rec['converged']!s:5s} "
                    f"decs={rec['n_ll_decreases_pre_newton']}/{rec['n_ll_decreases_newton']} "
                    f"ll={rec['final_ll']:.8f} steady={steady_s} "
                    f"vram={rec['peak_vram_gib']:.4f}GiB ptxas_w={len(rec['ptxas_warnings'])}",
                    flush=True,
                )
            else:
                print(
                    f"[A {spec['round']}] {spec['dtype']:7s} cs={spec['chunk_size']:6s} "
                    f"{spec['build']:6s}: FAILED rc={rec.get('returncode')} "
                    f"ptxas_w={len(rec.get('ptxas_warnings', []))}",
                    flush=True,
                )
            (out_dir / "part_a_eeg.json").write_text(
                json.dumps({"meta": meta, "runs": part_a}, indent=2), encoding="utf-8"
            )

    # ===== PART B: Toy 6 x 5,000 shifts =====
    if "B" in parts:
        print("\n=== PART B: Toy 6x5000 shifts (dtype=mixed, chunk_size=None) ===", flush=True)
        part_b: list[dict[str, Any]] = []
        for spec in matrix["B"]:
            rec = _record_child(spec)
            part_b.append(rec)
            if rec.get("status") == "ok":
                print(
                    f"[B {spec['round']}] estep={spec['estep']:5s} {spec['shift_mode']:12s} "
                    f"{spec['build']:6s}: n_iter={rec['n_iter']:4d} "
                    f"decs={rec['n_ll_decreases']:3d} ll={rec['final_ll']:.8f} "
                    f"ptxas_w={len(rec['ptxas_warnings'])}",
                    flush=True,
                )
            else:
                print(
                    f"[B {spec['round']}] estep={spec['estep']:5s} {spec['shift_mode']:12s} "
                    f"{spec['build']:6s}: FAILED rc={rec.get('returncode')} "
                    f"ptxas_w={len(rec.get('ptxas_warnings', []))}",
                    flush=True,
                )
            (out_dir / "part_b_toy.json").write_text(
                json.dumps({"meta": meta, "runs": part_b}, indent=2), encoding="utf-8"
            )

    # ===== PART C: GPU Pytest Verification =====
    if "C" in parts:
        print("\n=== PART C: GPU Pytest Verification ===", flush=True)
        part_c: dict[str, dict[str, Any]] = {}
        main_src = builds["main"]["src_root"]
        branch_src = builds["branch"]["src_root"]
        with tempfile.TemporaryDirectory(prefix="jamica_main_copy_") as tmp_dir:
            main_copy = Path(tmp_dir) / "main_with_branch_tests"
            shutil.copytree(main_src, main_copy)
            branch_acc_test = Path(branch_src) / "tests" / "test_accumulators.py"
            if branch_acc_test.is_file():
                (main_copy / "tests").mkdir(parents=True, exist_ok=True)
                shutil.copy2(branch_acc_test, main_copy / "tests" / "test_accumulators.py")
            if compute_tree_digest(main_copy)[0] != builds["main"]["source_digest"]:
                raise RuntimeError("Temporary main copy digest mismatch!")

            for pspec in matrix["C"]:
                name = str(pspec["name"])
                expected_fail = bool(pspec["expected_fail"])
                if name == "targeted_main":
                    cwd = str(main_copy)
                    py_path = str(main_copy)
                    label = builds["main"]["label"]
                else:
                    cwd = branch_src
                    py_path = branch_src
                    label = builds["branch"]["label"]
                res_p = run_pytest(
                    cwd=cwd,
                    py_path=py_path,
                    pytest_args=list(pspec["pytest_args"]),
                    log_path=out_dir / f"part_c_{name}.log",
                    label=label,
                    expected_fail=expected_fail,
                )
                part_c[name] = res_p
                print(
                    f"[C {name}] rc={res_p['returncode']} expected_fail={expected_fail} | "
                    f"{res_p['summary']} | ptxas_w={len(res_p['ptxas_warnings'])}",
                    flush=True,
                )
                if res_p["ptxas_warnings"]:
                    all_ptxas_warnings.append(
                        {"label": f"C/{name}", "warnings": res_p["ptxas_warnings"]}
                    )
                if not expected_fail and res_p["returncode"] != 0:
                    pytest_failures.append(
                        {
                            "name": name,
                            "returncode": res_p["returncode"],
                            "summary": res_p["summary"],
                        }
                    )
        (out_dir / "part_c_tests.json").write_text(
            json.dumps({"meta": meta, "tests": part_c}, indent=2), encoding="utf-8"
        )

    # ===== PART D: dtype='float32' Unchanged Check =====
    if "D" in parts:
        print("\n=== PART D: dtype='float32' Unchanged Check ===", flush=True)
        part_d_det: list[dict[str, Any]] = []
        for spec in matrix["D_det"]:
            extra_flag = str(spec.get("extra_xla_flag", ""))
            clean_spec = {k: v for k, v in spec.items() if k != "extra_xla_flag"}
            rec = _record_child(clean_spec, extra_xla_flag=extra_flag)
            part_d_det.append(rec)
            if rec.get("status") == "ok":
                steady = rec["steady_ms_per_iter"]
                steady_s = f"{steady:6.3f}ms" if steady is not None else "   n/a"
                print(
                    f"[D det {spec['round']}] ds={spec['dataset']:4s} M={spec['num_models']} "
                    f"{spec['build']:6s}: w_sha={rec['w_sha256'][:16]} "
                    f"ll={rec['final_ll']:.8f} steady={steady_s} "
                    f"ptxas_w={len(rec['ptxas_warnings'])}",
                    flush=True,
                )
            else:
                print(
                    f"[D det {spec['round']}] ds={spec['dataset']:4s} M={spec['num_models']} "
                    f"{spec['build']:6s}: FAILED rc={rec.get('returncode')}",
                    flush=True,
                )

        part_d_eeg: list[dict[str, Any]] = []
        for spec in matrix["D_eeg"]:
            rec = _record_child(spec)
            part_d_eeg.append(rec)
            if rec.get("status") == "ok":
                steady = rec["steady_ms_per_iter"]
                steady_s = f"{steady:6.3f}ms" if steady is not None else "   n/a"
                print(
                    f"[D f32-eeg {spec['round']}] {spec['build']:6s}: n_iter={rec['n_iter']:4d} "
                    f"decs={rec['n_ll_decreases_pre_newton']}/{rec['n_ll_decreases_newton']} "
                    f"ll={rec['final_ll']:.8f} steady={steady_s} "
                    f"vram={rec['peak_vram_gib']:.4f}GiB ptxas_w={len(rec['ptxas_warnings'])}",
                    flush=True,
                )
            else:
                print(
                    f"[D f32-eeg {spec['round']}] {spec['build']:6s}: "
                    f"FAILED rc={rec.get('returncode')}",
                    flush=True,
                )

        (out_dir / "part_d_float32.json").write_text(
            json.dumps({"meta": meta, "det_runs": part_d_det, "eeg_runs": part_d_eeg}, indent=2),
            encoding="utf-8",
        )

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
        "\n=== ALL PARTS COMPLETED CLEANLY | total_ptxas_warnings=0 | failed_runs=0 ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
