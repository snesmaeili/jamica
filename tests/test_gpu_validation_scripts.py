"""CPU-only tests for the standalone GPU validation drivers under scripts/gpu_validation/."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts" / "gpu_validation"
TASK1_SCRIPT = SCRIPTS_DIR / "run_task1_tf32_gpu.py"
TASK2_SCRIPT = SCRIPTS_DIR / "run_task2_autochunk_gpu.py"
TASK3_SCRIPT = SCRIPTS_DIR / "run_task3_mm_pallas_gpu.py"

pytestmark = pytest.mark.skipif(
    not SCRIPTS_DIR.is_dir(),
    reason="scripts/gpu_validation is not packaged in sdist distributions",
)


def _make_fake_build(root: Path, marker: str) -> Path:
    pkg = root / "jamica"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(f'"""Fake jamica build {marker}."""\n', encoding="utf-8")
    (pkg / "marker.py").write_text(f'BUILD_MARKER = "{marker}"\n', encoding="utf-8")
    return root


def _make_dummy_eeg(path: Path) -> Path:
    rng = np.random.default_rng(0)
    np.save(path, rng.standard_normal((8, 64), dtype=np.float64))
    return path


def _run_driver(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("script", "no_data_parts"),
    [
        (TASK1_SCRIPT, "B,C"),
        (TASK2_SCRIPT, "E"),
        (TASK3_SCRIPT, "D"),
    ],
)
def test_dry_run_without_data_for_non_eeg_parts(
    tmp_path: Path, script: Path, no_data_parts: str
) -> None:
    """Both drivers succeed in --dry-run without --data when non-EEG parts are selected."""
    main_dir = _make_fake_build(tmp_path / "main_tree", "main")
    branch_dir = _make_fake_build(tmp_path / "branch_tree", "branch")

    proc = _run_driver(
        script,
        "--build",
        f"main={main_dir}",
        "--build",
        f"branch={branch_dir}",
        "--parts",
        no_data_parts,
        "--dry-run",
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"

    plan = json.loads(proc.stdout)
    assert plan["dry_run"] is True
    assert plan["jamica_no_cache"] == "1"
    assert plan["data_path"] is None
    assert plan["total_planned_runs"] > 0

    for name, expected_root in (("main", main_dir), ("branch", branch_dir)):
        info = plan["builds"][name]
        assert Path(info["jamica_file"]).resolve().is_relative_to(expected_root.resolve())
        assert len(info["source_digest"]) == 64
        assert info["source_py_files"] == 2
    assert plan["builds"]["main"]["source_digest"] != plan["builds"]["branch"]["source_digest"]


def test_task1_dry_run_full_matrix_and_alternating_order(tmp_path: Path) -> None:
    """Task 1 --dry-run validates builds, digests, and alternating r1/r2 matrix."""
    main_dir = _make_fake_build(tmp_path / "main_tree", "main_v1")
    branch_dir = _make_fake_build(tmp_path / "branch_tree", "branch_v2")
    data_file = _make_dummy_eeg(tmp_path / "eeg.npy")
    out_dir = tmp_path / "out_task1"

    proc = _run_driver(
        TASK1_SCRIPT,
        "--build",
        f"main={main_dir}",
        "--build",
        f"branch={branch_dir}",
        "--data",
        str(data_file),
        "--out",
        str(out_dir),
        "--dry-run",
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert not out_dir.exists()

    plan = json.loads(proc.stdout)
    assert plan["parts"] == ["A", "B", "C", "D"]
    part_a = plan["planned_matrix"]["A"]
    r1_builds = [r["build"] for r in part_a if r["round"] == "r1"]
    r2_builds = [r["build"] for r in part_a if r["round"] == "r2"]
    assert r1_builds[:2] == ["main", "branch"]
    assert r2_builds[:2] == ["branch", "main"]


def test_task2_dry_run_three_way_builds_and_alternating_order(tmp_path: Path) -> None:
    """Task 2 --dry-run supports optional before_reject build and alternating r1/r2 order."""
    main_dir = _make_fake_build(tmp_path / "main_tree", "main_v1")
    before_dir = _make_fake_build(tmp_path / "before_tree", "before_v2")
    branch_dir = _make_fake_build(tmp_path / "branch_tree", "branch_v3")
    data_file = _make_dummy_eeg(tmp_path / "eeg.npy")
    out_dir = tmp_path / "out_task2"

    proc = _run_driver(
        TASK2_SCRIPT,
        "--build",
        f"main={main_dir}",
        "--build",
        f"before_reject={before_dir}",
        "--build",
        f"branch={branch_dir}",
        "--data",
        str(data_file),
        "--out",
        str(out_dir),
        "--dry-run",
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert not out_dir.exists()

    plan = json.loads(proc.stdout)
    assert plan["parts"] == ["A", "B", "C", "D", "E"]
    assert set(plan["builds"].keys()) == {"main", "before_reject", "branch"}

    part_c_auto = [r for r in plan["planned_matrix"]["C"] if r["part"] == "C_reject_auto"]
    r1_order = [r["build"] for r in part_c_auto if r["round"] == 1][:3]
    r2_order = [r["build"] for r in part_c_auto if r["round"] == 2][:3]
    assert r1_order == ["main", "before_reject", "branch"]
    assert r2_order == ["branch", "before_reject", "main"]


def test_task3_dry_run_full_matrix_and_alternating_order(tmp_path: Path) -> None:
    """Task 3 --dry-run validates builds, digests, chunk sizes, and alternating r1/r2 order."""
    main_dir = _make_fake_build(tmp_path / "main_tree", "main_v1")
    branch_dir = _make_fake_build(tmp_path / "branch_tree", "branch_v2")
    data_file = _make_dummy_eeg(tmp_path / "eeg.npy")
    out_dir = tmp_path / "out_task3"

    proc = _run_driver(
        TASK3_SCRIPT,
        "--build",
        f"main={main_dir}",
        "--build",
        f"branch={branch_dir}",
        "--data",
        str(data_file),
        "--out",
        str(out_dir),
        "--dry-run",
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert not out_dir.exists()

    plan = json.loads(proc.stdout)
    assert plan["parts"] == ["A", "B", "C", "D"]
    assert set(plan["builds"].keys()) == {"main", "branch"}

    part_a2 = [r for r in plan["planned_matrix"]["A"] if r["part"] == "A2_fused_bit_identity"]
    assert [r["build"] for r in part_a2 if r["round"] == 1][:2] == ["main", "branch"]
    assert [r["build"] for r in part_a2 if r["round"] == 2][:2] == ["branch", "main"]
    assert all(r["deterministic_ops"] is True for r in part_a2)

    part_b = plan["planned_matrix"]["B"]
    assert [r["build"] for r in part_b if r["round"] == 1][:2] == ["main", "branch"]
    assert [r["build"] for r in part_b if r["round"] == 2][:2] == ["branch", "main"]
    assert {r["chunk_size"] for r in part_b} == {131072}

    part_c = plan["planned_matrix"]["C"]
    assert {r["chunk_size"] for r in part_c} == {None, 131072}


@pytest.mark.parametrize("script", [TASK1_SCRIPT, TASK2_SCRIPT, TASK3_SCRIPT])
def test_dry_run_rejects_invalid_builds_and_missing_data(tmp_path: Path, script: Path) -> None:
    """Both drivers fail with clear errors on invalid --build specs or missing --data."""
    main_dir = _make_fake_build(tmp_path / "main_tree", "main")
    empty_dir = tmp_path / "not_a_package"
    empty_dir.mkdir()

    # 1. Missing required 'branch' build.
    p_missing = _run_driver(script, "--build", f"main={main_dir}", "--dry-run")
    assert p_missing.returncode != 0
    assert "branch" in p_missing.stderr.lower()

    # 2. Build directory without jamica/__init__.py.
    p_no_pkg = _run_driver(
        script,
        "--build",
        f"main={main_dir}",
        "--build",
        f"branch={empty_dir}",
        "--dry-run",
    )
    assert p_no_pkg.returncode != 0
    assert "__init__.py" in p_no_pkg.stderr

    # 3. Non-existent build path.
    p_nonexist = _run_driver(
        script,
        "--build",
        f"main={main_dir}",
        "--build",
        f"branch={tmp_path / 'does_not_exist'}",
        "--dry-run",
    )
    assert p_nonexist.returncode != 0

    # 4. Malformed --build (missing '=').
    p_bad_fmt = _run_driver(script, "--build", "main_without_equals", "--dry-run")
    assert p_bad_fmt.returncode != 0

    # 5. Missing --data when EEG-requiring part A is selected.
    branch_dir = _make_fake_build(tmp_path / "branch_tree", "branch")
    p_no_data = _run_driver(
        script,
        "--build",
        f"main={main_dir}",
        "--build",
        f"branch={branch_dir}",
        "--parts",
        "A",
        "--dry-run",
    )
    assert p_no_data.returncode != 0
    assert "--data" in p_no_data.stderr
