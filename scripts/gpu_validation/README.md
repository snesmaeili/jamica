# GPU Validation Drivers

Standalone, paired GPU validation scripts and generic SLURM launcher templates for verifying jamica GPU solver changes on real CUDA hardware:

- `run_task1_tf32_gpu.py` — mixed-precision IEEE `float32` matmul precision vs. TF32 truncation (Task 1).
- `run_task2_autochunk_gpu.py` — Pallas-aware `chunk_size="auto"` VRAM sizing and sample-rejection chunking (Task 2).
- `run_task3_mm_pallas_gpu.py` — multi-model register-resident Pallas/Triton GPU E-step correctness, speed, and peak VRAM (Task 3).
- `submit_fir_mig.sh` — single MIG-slice SLURM template (e.g., H100 `3g.40gb` on `fir`).
- `submit_tamia_node.sh` — whole-node 4-GPU parallel SLURM template (e.g., 4x H100 80 GB on `tamia`).

These scripts live under `scripts/` and are excluded from both the sdist and wheel distributions.

## Validation Guarantees

Both Python drivers enforce the following invariants on every run:

1. **Isolated subprocess per run**: every benchmark fit and every `pytest` invocation runs in a fresh Python subprocess with `PYTHONPATH` and `cwd` pinned to the target staged source tree.
1. **Alternating `r1`/`r2` execution order**: round 1 runs `main -> branch` (or `main -> before_reject -> branch`) and round 2 reverses the order to control for thermal, cache, and clock drift.
1. **Cryptographic and import provenance**: every build records a SHA-256 digest of all `jamica/**/*.py` files and verifies in each subprocess that `jamica.__file__` resolves inside the staged tree.
1. **Disabled persistent cache**: `JAMICA_NO_CACHE=1` is forced in every subprocess environment.
1. **Strict `ptxas` warning check**: stdout and stderr of every child fit and `pytest` run are scanned for `ptxas` or miscompilation diagnostics; any hit fails the driver with exit code `2`.
1. **CPU-only `--dry-run`**: validates `--build`, `--data`, `--parts`, SHA-256 digests, and `jamica.__file__` provenance and prints the full planned run matrix as JSON without requiring a GPU.

## Staging Builds with `git archive`

Stage clean, read-only source snapshots from Git commits so editable installs or uncommitted edits cannot leak across builds:

```bash
export WORK_DIR="/path/to/your/work_dir"
mkdir -p "${WORK_DIR}/src" "${WORK_DIR}/results" "${WORK_DIR}/logs" "${WORK_DIR}/data"

# Stage baseline (main) and candidate branch from a local jamica clone:
mkdir -p "${WORK_DIR}/src/main" "${WORK_DIR}/src/branch"
git -C /path/to/jamica archive <main_ref> | tar -x -C "${WORK_DIR}/src/main"
git -C /path/to/jamica archive <branch_ref> | tar -x -C "${WORK_DIR}/src/branch"

# Optional third build for Task 2 Part C (3-way rejection comparison):
mkdir -p "${WORK_DIR}/src/before_reject"
git -C /path/to/jamica archive <before_reject_ref> | tar -x -C "${WORK_DIR}/src/before_reject"
```

Prepare a 2-D `(n_channels, n_samples)` NumPy `.npy` EEG array (for example, `ds004505` subject 01 at `(120, 785328)` in `float64`) at `${WORK_DIR}/data/ds004505_sub01_eeg.npy` for parts that load real EEG data (`A` and `D` in Task 1; `A`, `B`, `C`, and `D` in Task 2).

Verify the staged builds on a CPU or login node with `--dry-run` before submitting a GPU job:

```bash
python scripts/gpu_validation/run_task1_tf32_gpu.py \
  --build main="${WORK_DIR}/src/main" \
  --build branch="${WORK_DIR}/src/branch" \
  --data "${WORK_DIR}/data/ds004505_sub01_eeg.npy" \
  --out "${WORK_DIR}/results/task1_check" \
  --dry-run

python scripts/gpu_validation/run_task2_autochunk_gpu.py \
  --build main="${WORK_DIR}/src/main" \
  --build branch="${WORK_DIR}/src/branch" \
  --data "${WORK_DIR}/data/ds004505_sub01_eeg.npy" \
  --out "${WORK_DIR}/results/task2_check" \
  --dry-run

python scripts/gpu_validation/run_task3_mm_pallas_gpu.py \
  --build main="${WORK_DIR}/src/main" \
  --build branch="${WORK_DIR}/src/branch" \
  --data "${WORK_DIR}/data/ds004505_sub01_eeg.npy" \
  --out "${WORK_DIR}/results/task3_check" \
  --dry-run
```

For fast GPU smoke checks, both drivers also accept `--parts`, `--rounds 1`, `--quick`, and `--max-iter N`.

## Submitting on `fir` and `tamia`

Both SLURM templates expose account, partition, working directory, virtual environment, cache, and module names as configurable variables at the top of the file and via `JAMICA_*` environment variables.

### Single MIG slice (`fir`)

```bash
sbatch \
  --account="<your_account>" \
  --output="${WORK_DIR}/logs/%x_%j.out" \
  --error="${WORK_DIR}/logs/%x_%j.err" \
  --export=ALL,JAMICA_WORK_DIR="${WORK_DIR}",JAMICA_VENV_DIR="${WORK_DIR}/.venv" \
  scripts/gpu_validation/submit_fir_mig.sh \
  python "${WORK_DIR}/src/branch/scripts/gpu_validation/run_task1_tf32_gpu.py" \
    --build main="${WORK_DIR}/src/main" \
    --build branch="${WORK_DIR}/src/branch" \
    --data "${WORK_DIR}/data/ds004505_sub01_eeg.npy" \
    --out "${WORK_DIR}/results/task1_fir"
```

### Whole-node 4-GPU parallel (`tamia`)

Put 1 to 4 independent commands into a commands file (one per line; `#` comments and blank lines are ignored) or pass them as positional arguments:

```bash
cat > "${WORK_DIR}/cmds.txt" <<EOF
python ${WORK_DIR}/src/branch/scripts/gpu_validation/run_task1_tf32_gpu.py --build main=${WORK_DIR}/src/main --build branch=${WORK_DIR}/src/branch --data ${WORK_DIR}/data/ds004505_sub01_eeg.npy --out ${WORK_DIR}/results/task1_tamia
python ${WORK_DIR}/src/branch/scripts/gpu_validation/run_task2_autochunk_gpu.py --build main=${WORK_DIR}/src/main --build branch=${WORK_DIR}/src/branch --data ${WORK_DIR}/data/ds004505_sub01_eeg.npy --out ${WORK_DIR}/results/task2_tamia
EOF

sbatch \
  --account="<your_account>" \
  --partition="<your_partition>" \
  --time=02:00:00 \
  --output="${WORK_DIR}/logs/%x_%j.out" \
  --error="${WORK_DIR}/logs/%x_%j.err" \
  --export=ALL,JAMICA_WORK_DIR="${WORK_DIR}",JAMICA_VENV_DIR="${WORK_DIR}/.venv" \
  scripts/gpu_validation/submit_tamia_node.sh \
  --cmds-file "${WORK_DIR}/cmds.txt"
```

## Task 1 (`run_task1_tf32_gpu.py`): What Each Part Measures & Pass Criteria

| Part  | Workload                                                                                                                                                          | What It Checks                                                                                                                   |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| **A** | Real EEG (`pcakeep=64`, `max_iter=1000`, default stopping), `dtype` in `{float64, mixed}`, `chunk_size` in `{4096, 207757, None, auto}`                           | `mixed` avoids TF32 early `minlrate` termination and matches `float64` final LL without regressing `float64` throughput or VRAM. |
| **B** | Synthetic `6 x 5000` Laplace mixture with 1-ULP `float32` shifts (`unshifted`, `f32_seed_100..102`), `estep` in `{auto, fused}`, `dtype="mixed"`, `max_iter=2000` | Eliminates TF32-induced early stopping across both Pallas (`auto`) and XLA (`fused`) E-step paths.                               |
| **C** | Targeted TF32 tests on `main` (expected fail pre-fix) and `branch`, plus full `pytest --backend=gpu -m gpu` on `branch`                                           | Regression tests fail on pre-fix `main` and pass on `branch`; full GPU suite passes cleanly.                                     |
| **D** | `dtype="float32"` deterministic runs (`--xla_gpu_deterministic_ops=true`, `max_iter=200`, `toy` & EEG, `M in {1, 2}`) + 1000-iter EEG `float32`                   | Explicit `dtype="float32"` stays bit-identical in `W` (SHA-256) with unchanged speed and VRAM.                                   |

### Task 1 Reference Numbers (`fir` Job `8410630`)

Hardware: NVIDIA H100 80 GB HBM3 MIG `3g.40gb`, CUDA `12.9 V12.9.86`, `main` `141090b` vs. `branch` `c16c19f`.

- **Global**: `total_ptxas_warnings = 0`, `failed_runs = 0`.
- **Part A (`ds004505`, `pcakeep=64`, `max_iter=1000`)**:
  - `float64`: unchanged across all four chunk sizes (`n_iter=1000`, `decs=8/0`, `final_ll=10.694887`, steady `10.76–19.56 ms/iter`, peak VRAM `0.4474–1.5607 GiB`).
  - `mixed`: pre-fix `main` stopped early at `n_iter=389–465` (`82` Newton LL decreases, `final_ll=10.6884–10.6940`); fixed `branch` reached `n_iter=1000` on every chunk size (`0–3` Newton LL decreases, `final_ll=10.694885–10.694888`, within `~2e-6` of `float64`), steady `4.67–5.02 ms/iter` for `207757`/`None`/`auto` (`14.32 ms/iter` for `4096`), identical VRAM (`0.5620–0.8117 GiB`).
- **Part B (`toy 6x5000`, `dtype="mixed"`, `max_iter=2000`)**:
  - `branch` consistently ran `n_iter=897–995` with `final_ll=-1.45764` to `-1.45758` across all shifts and both `estep` paths; pre-fix `main` dropped to `n_iter=257–365` and stalled at `final_ll=-1.45876` to `-1.45842`.
- **Part C (GPU pytest)**:
  - Targeted TF32 tests: `2 failed` on `main` (`rc=1`), `2 passed` on `branch` (`rc=0`).
  - Full `-m gpu` suite on `branch`: `184 passed, 1 skipped` (`rc=0`).
- **Part D (`dtype="float32"` invariance)**:
  - Deterministic `W` SHA-256 matched bit-for-bit across `main` and `branch` in both `r1` and `r2` (`toy M=1`: `811a3c1667168bcd`, `toy M=2`: `35a278b7e557661b`, `ds004505 M=1`: `2c024a07bd494353`, `ds004505 M=2`: `99a580795028303c`).
  - 1000-iter `ds004505` `float32`: steady `4.348–4.352 ms/iter` and peak VRAM `0.8117 GiB` on both builds.

**Pass criteria**: `0` `ptxas` warnings; `branch` `mixed` reaches `n_iter=1000` with `<= 5` Newton LL decreases and `final_ll` within `1e-5` of `float64`; Part B reaches `n_iter >= 850` with `final_ll > -1.4580` across all shifts; Part C targeted tests pass on `branch` and full `-m gpu` exits `0`; Part D deterministic `W` SHA-256 is bit-identical between `main` and `branch`.

## Task 2 (`run_task2_autochunk_gpu.py`): What Each Part Measures & Pass Criteria

| Part  | Workload                                                                                                                                                              | What It Checks                                                                                                                        |
| ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| **A** | Real EEG (`pcakeep=64`, `num_mix_comps=3`, `chunk_size="auto"`, `estep="auto"`, `max_iter=200`), `float64` and `mixed`                                                | Eligible Pallas GPU fits select full batch (`effective_chunk_size_=None`) with lower ms/iter and peak VRAM below the Pallas estimate. |
| **B** | Second shapes (`pcakeep=64, num_mix_comps=8` and `pcakeep=None, num_mix_comps=3`), `float64` and `mixed`, `max_iter=100`                                              | Pallas auto-chunk sizing generalizes across higher mixture counts and larger component counts (`peak/est < 1.0`).                     |
| **C** | Sample rejection (`do_reject=True`, `max_iter=20`) on `estep="auto"` (`main`, optional `before_reject`, `branch`) and `estep="fused"` + `mixed` (`main` vs. `branch`) | E-step stays full-batch while rejection passes chunk via the state-dtype XLA estimate; non-kernel `estep="fused"` is unchanged.       |
| **D** | Reduced VRAM budget (~5 GiB free via real device-allocated `uint8` array), `pcakeep=64`, `float64`, `max_iter=100`                                                    | Under tight real VRAM, Pallas auto-chunking falls back below full batch cleanly with `peak/est <= 1.0` and no OOM.                    |
| **E** | Full `pytest --backend=gpu -q` on `branch`, plus `branch`'s `test_gpu_auto_chunk_size_prefers_full_batch_for_pallas` on `main`                                        | Auto-chunk GPU test fails on pre-fix `main` and passes on `branch`; full GPU suite passes with zero `ptxas` warnings.                 |

### Task 2 Reference Numbers (`tamia` Job `871234`)

Hardware: NVIDIA H100 80 GB HBM3, CUDA `12.9 V12.9.86`, `main` `141090b` vs. `before_reject` `4573877` vs. `branch` `dc072d3`.

- **Global**: `ptxas_warning_count = 0`, `failed_run_count = 0`.
- **Part A (`ds004505`, `pcakeep=64`, `num_mix_comps=3`, `chunk_size="auto"`)**:
  - `float64`: `main` chunked at `eff_chunk=239567` (`5.98–6.01 ms/iter`, `0.7800 GiB` peak VRAM, XLA est `4.0000 GiB`); `branch` ran full-batch `eff_chunk=None` (`used_pallas=True`, `5.47–5.49 ms/iter`, `1.5607 GiB` peak vs. `1.8782 GiB` Pallas est, `peak/est=0.8309`).
  - `mixed`: `main` chunked at `eff_chunk=479135` (`2.59 ms/iter`, `0.6616 GiB`); `branch` ran full-batch `eff_chunk=None` (`used_pallas=True`, `2.52 ms/iter`, `0.8117 GiB` peak vs. `0.9391 GiB` Pallas est, `peak/est=0.8644`).
- **Part B (second shapes, `chunk_size="auto"`)**:
  - `pcakeep=64, num_mix_comps=8`: `main` chunked at `93190` (`float64`, `16.50–16.53 ms/iter`) / `186381` (`mixed`, `6.41–6.42 ms/iter`); `branch` ran full-batch `eff_chunk=None` (`15.59–15.71 ms/iter` `float64`, `1.5607 GiB`, `peak/est=0.8309`; `5.80–5.81 ms/iter` `mixed`, `0.8117 GiB`, `peak/est=0.8644`).
  - `pcakeep=None` (120 components), `num_mix_comps=3`: `main` chunked at `127795` (`float64`, `11.32 ms/iter`) / `255591` (`mixed`, `5.03–5.06 ms/iter`); `branch` ran full-batch `eff_chunk=None` (`10.07 ms/iter` `float64`, `2.8716 GiB` vs. `3.5165 GiB` est, `peak/est=0.8166`; `4.54–4.58 ms/iter` `mixed`, `1.4673 GiB` vs. `1.7583 GiB` est, `peak/est=0.8345`).
- **Part C (`do_reject=True`, `pcakeep=64`, `max_iter=20`)**:
  - `estep="auto"`: `before_reject` passed `rej_chunks=[None, None, None]` (`1.9352 GiB` `float64` / `1.7479 GiB` `mixed`); `branch` kept E-step full-batch (`eff_chunk=None`) while chunking rejection passes at `[239567, 239567, 239567]` (`n_rejected_=38221–38222`), reducing peak VRAM to `1.5607 GiB` (`float64`) and `0.8117 GiB` (`mixed`).
  - `estep="fused"`, `dtype="mixed"`: non-kernel path unchanged (`eff_chunk=479135`, `used_pallas=False`, `rej_chunks=[479135, 479135, 479135]`, peak `1.9119 GiB` on both `main` and `branch`).
- **Part D (reduced VRAM budget, `~5 GiB` free via real device array, `float64`, `pcakeep=64`)**:
  - `main` chunked at `eff_chunk=69255` (`6.60–6.61 ms/iter`, `0.5699 GiB` above dummy); `branch` chunked at `eff_chunk=483491` (`used_pallas=True`, `5.74 ms/iter`, `1.1326 GiB` above dummy vs. `1.1563 GiB` est, `peak/est=0.9795`, no OOM).
- **Part E (GPU pytest)**:
  - `branch`'s `test_gpu_auto_chunk_size_prefers_full_batch_for_pallas` failed on pre-fix `main` (`1 failed`, `rc=1`).
  - Note: `tamia 871234` evaluated `dc072d3` before Task 1's TF32 fix was merged (`499 passed, 32 failed, 36 skipped`, `0` `ptxas` warnings, with failures driven by pre-TF32-fix mixed-precision checks); against post-Task-1 `main`, the full GPU suite passes cleanly.

**Pass criteria**: `0` `ptxas` warnings and `0` OOM/child failures; Parts A and B select `eff_chunk=None` with `used_pallas=True`, faster steady `ms/iter` than chunked XLA, and `peak/est < 1.0`; Part C chunks rejection passes via the state-dtype XLA chunk size while leaving `estep="fused"` unchanged; Part D falls back cleanly below full batch with `peak/est <= 1.0`; Part E targeted test fails on pre-fix `main` and passes on `branch`.

## Task 3 (`run_task3_mm_pallas_gpu.py`): What Each Part Measures & Pass Criteria

| Part  | Workload                                                                                                                                                          | What It Checks                                                                                                                                                                                                      |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **A** | Real EEG (`pcakeep=64`, `chunk_size=131072`, `M in {2, 3}`, `dtype in {float64, float32}`): A1 1-iter & 50-iter (`auto` vs. `fused`) and A2 50-iter (`fused` det) | 1-iter `float64` matches XLA (`max\|dW\| <= 1e-10 * max\|W\|`), `float32` matches within `2x` XLA error, kernel dispatches iff `branch` + `auto`, and A2 `estep="fused"` is bit-identical to `main` in `W` SHA-256. |
| **B** | Real EEG (`pcakeep=64`, `chunk_size=131072`, `M in {2, 3}`, `dtype in {float64, float32}`, `max_iter=200`, `newt_start=50`, `estep="auto"`, `r1`/`r2`)            | Sustained multi-model throughput speedup (`branch/main` steady `ms/iter` over iterations `60..199`) across alternating rounds.                                                                                      |
| **C** | Real EEG (`pcakeep=64`, `M in {2, 3}`, `dtype in {float64, float32}`, `max_iter=5`, `chunk_size in {None, 131072}`, `estep="auto"`)                               | Separates EM-loop peak VRAM (`peak_bytes_before_posteriors`) from full-fit peak VRAM (post-fit XLA `compute_model_posteriors`), validating why `num_models > 1` auto-chunking keeps the XLA memory estimate.        |
| **D** | Full `pytest --backend=gpu -q` on `branch` and `main` (or targeted `test_gpu_pallas_mm` tests in `--quick` mode)                                                  | Zero branch-only failures, `jamica.__file__` provenance verified, and `0` `ptxas` warnings.                                                                                                                         |

### Task 3 Reference Numbers (`fir` Jobs `8409540` / `8429722` and `tamia` Jobs `873250` / `873915`)

- **Post-merge `tamia` (`873915`, NVIDIA H100 80 GB HBM3, CUDA `12.9 V12.9.86`, `main` `0230ba5` vs. `branch` `a902066`)**:
  - **Global**: `all_criteria_passed = True`, `ptxas_warning_count = 0`, `failed_run_count = 0`.
  - **Part A**: A1 1-iter `float64` `max|dW| = 0.0` and `|dLL| = 0.0` (`M=2, 3`); `float32` `err_ratio_kernel_over_xla = 1.0` (`1.32e-7`); A2 `estep="fused"` bit-identical `W` SHA-256 across all 8 `(round, M, dtype)` pairs.
  - **Part B (`ds004505`, `pcakeep=64`, `chunk_size=131072`, `max_iter=200`)**:
    - `M=2, float64`: `27.71–27.72 ms/iter` (`main`) → `13.04–13.05 ms/iter` (`branch`), `ratio = 0.4705–0.4707` (**`2.12–2.13x`**).
    - `M=2, float32`: `12.50 ms/iter` → `5.96–5.99 ms/iter`, `ratio = 0.4771–0.4786` (**`2.09–2.10x`**).
    - `M=3, float64`: `40.40–40.52 ms/iter` → `18.20–18.21 ms/iter`, `ratio = 0.4494–0.4504` (**`2.22–2.23x`**).
    - `M=3, float32`: `17.72–17.79 ms/iter` → `7.83 ms/iter`, `ratio = 0.4399–0.4418` (**`2.26–2.27x`**).
  - **Part C (memory)**: full-batch (`chunk_size=None`) `float64` EM-loop peak is `3.48 GiB` (`M=2`) / `4.97 GiB` (`M=3`) (`~0.12x` XLA formula), while post-fit XLA `compute_model_posteriors` peaks at `14.62 GiB` (`M=2`) / `21.74 GiB` (`M=3`) (`~0.56x` XLA formula, `~4.4x` above EM peak); `chunk_size=131072` keeps full-fit peak to `2.83 GiB` (`M=2`) / `4.02 GiB` (`M=3`).
  - **Deterministic scan parity (`tamia 873915` GPU 3, `--xla_gpu_deterministic_ops=true`)**: `tests/test_scan_loop.py --backend=gpu` passed `15/15` bit-exact.
- **Pre-merge `fir` (`8409540` & `8429722`, NVIDIA H100 MIG `3g.40gb`, CUDA `12.9 V12.9.86`)**:
  - Part B `float64`/`float32` speedups: `2.06–2.13x` (`float64`) and `2.26–2.41x` (`float32`), `0` `ptxas` warnings.
  - `mixed` (post-Task-1 TF32 fix, `8429722`): `272 passed, 1 skipped` on `-m gpu`; 1-iter `max|W_kernel - W_xla| = 1.4e-9`; 50-iter `err_ratio_kernel_over_xla = 1.07–1.53`.

**Pass criteria**: `0` `ptxas` warnings and `0` failed child runs; Part A1 1-iter `float64` `max|dW| <= 1e-10 * max|W|` and `float32` `err_kernel <= 2 * err_xla`; kernel dispatch spy fires iff `build == "branch"` and `estep == "auto"`; Part A2 `estep="fused"` matches `main` bit-for-bit in `W` SHA-256 across all rounds; Part D pytest exits `0` with `0` `ptxas` warnings.
