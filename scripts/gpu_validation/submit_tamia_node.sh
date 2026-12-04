#!/bin/bash
#SBATCH --job-name=jamica_tamia_node
#SBATCH --account=CHANGE_ME_ACCOUNT
#SBATCH --partition=CHANGE_ME_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=48
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Whole-node 4-GPU parallel SLURM launcher template (e.g., tamia).
# Runs 1..4 independent commands in parallel, pinned to CUDA_VISIBLE_DEVICES=0..3,
# with separate per-GPU .out/.err logs, waits for all, and exits nonzero if any fails.
#
# Override SLURM directives and paths on the command line when submitting:
#   sbatch --account=<your_account> \
#          --partition=<your_partition> \
#          --output=/path/to/logs/%x_%j.out \
#          --error=/path/to/logs/%x_%j.err \
#          --export=ALL,JAMICA_WORK_DIR=/path/to/work,JAMICA_VENV_DIR=/path/to/.venv \
#          scripts/gpu_validation/submit_tamia_node.sh "cmd_gpu0" "cmd_gpu1"
#
# Or pass a newline-delimited commands file (blank lines and # comments ignored):
#   sbatch [sbatch-opts] scripts/gpu_validation/submit_tamia_node.sh --cmds-file /path/to/cmds.txt

set -euo pipefail

# --- Configurable variables (override via environment or edit below) ---
SLURM_ACCOUNT="${JAMICA_SLURM_ACCOUNT:-CHANGE_ME_ACCOUNT}"
SLURM_PARTITION="${JAMICA_SLURM_PARTITION:-CHANGE_ME_PARTITION}"
WORK_DIR="${JAMICA_WORK_DIR:-${PWD}}"
VENV_DIR="${JAMICA_VENV_DIR:-${WORK_DIR}/.venv}"
LOG_DIR="${JAMICA_LOG_DIR:-${WORK_DIR}/logs}"
CACHE_DIR="${JAMICA_CACHE_DIR:-${WORK_DIR}/cache}"
TMP_ROOT="${JAMICA_TMP_DIR:-${WORK_DIR}/tmp}"
STDENV_MODULE="${JAMICA_STDENV_MODULE:-StdEnv/2023}"
PYTHON_MODULE="${JAMICA_PYTHON_MODULE:-python/3.11}"
CUDA_MODULE="${JAMICA_CUDA_MODULE:-cuda/12.9}"

mkdir -p \
  "${LOG_DIR}" \
  "${CACHE_DIR}/pip" \
  "${CACHE_DIR}/xdg" \
  "${CACHE_DIR}/triton" \
  "${CACHE_DIR}/mne_data" \
  "${TMP_ROOT}"

if command -v module >/dev/null 2>&1; then
  module purge
  module load "${STDENV_MODULE}" "${PYTHON_MODULE}" "${CUDA_MODULE}"
fi

if [[ -n "${EBROOTCUDA:-}" ]]; then
  export XLA_FLAGS="--xla_gpu_cuda_data_dir=${EBROOTCUDA}${XLA_FLAGS:+ ${XLA_FLAGS}}"
fi

export PIP_CACHE_DIR="${CACHE_DIR}/pip"
export XDG_CACHE_HOME="${CACHE_DIR}/xdg"
export TRITON_CACHE_DIR="${CACHE_DIR}/triton"
export MNE_DATA="${CACHE_DIR}/mne_data"
export TMPDIR="${SLURM_TMPDIR:-${TMP_ROOT}}"
export JAMICA_NO_CACHE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
  echo "ERROR: Virtual environment not found at ${VENV_DIR}" >&2
  exit 2
fi
# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"

echo "=== Whole-Node 4-GPU Preflight ==="
date
hostname
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-local} SLURM_JOB_NAME=${SLURM_JOB_NAME:-jamica_tamia_node}"
echo "ACCOUNT_HINT=${SLURM_ACCOUNT} PARTITION_HINT=${SLURM_PARTITION}"
echo "WORK_DIR=${WORK_DIR} VENV_DIR=${VENV_DIR} LOG_DIR=${LOG_DIR} TMPDIR=${TMPDIR}"
nvidia-smi -L
ptxas --version
python --version
echo "XLA_FLAGS=${XLA_FLAGS:-}"
echo "JAMICA_NO_CACHE=${JAMICA_NO_CACHE}"

python - <<'PY'
import sys
import jax

devs = jax.devices()
gpu_devs = [d for d in devs if d.platform == "gpu"]
print("jax.devices():", devs)
if not gpu_devs:
    print("ERROR: JAX sees no GPU devices!", file=sys.stderr)
    sys.exit(1)
PY

CMDS=()
if [[ "${1:-}" == "--cmds-file" ]]; then
  if [[ -z "${2:-}" || ! -f "${2}" ]]; then
    echo "ERROR: --cmds-file requires an existing file path" >&2
    exit 2
  fi
  while IFS= read -r line || [[ -n "${line}" ]]; do
    [[ -z "${line// }" || "${line}" =~ ^[[:space:]]*# ]] && continue
    CMDS+=("${line}")
  done < "${2}"
else
  for arg in "$@"; do
    CMDS+=("${arg}")
  done
fi

N_CMDS="${#CMDS[@]}"
if (( N_CMDS < 1 || N_CMDS > 4 )); then
  echo "ERROR: expected 1..4 commands, got ${N_CMDS}" >&2
  exit 2
fi

PIDS=()
GPU_OUTS=()
GPU_ERRS=()
JOB_TAG="${SLURM_JOB_NAME:-jamica_tamia_node}_${SLURM_JOB_ID:-local}"

for i in "${!CMDS[@]}"; do
  cmd="${CMDS[$i]}"
  out_log="${LOG_DIR}/${JOB_TAG}_gpu${i}.out"
  err_log="${LOG_DIR}/${JOB_TAG}_gpu${i}.err"
  GPU_OUTS+=("${out_log}")
  GPU_ERRS+=("${err_log}")
  echo "[LAUNCH GPU ${i}] out=${out_log} err=${err_log} cmd=${cmd}"
  (
    export CUDA_VISIBLE_DEVICES="${i}"
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    bash -c "${cmd}"
  ) > "${out_log}" 2> "${err_log}" &
  PIDS+=("$!")
done

FAIL_COUNT=0
for i in "${!PIDS[@]}"; do
  pid="${PIDS[$i]}"
  set +e
  wait "${pid}"
  rc=$?
  set -e
  echo "[DONE GPU ${i}] pid=${pid} rc=${rc} out=${GPU_OUTS[$i]} err=${GPU_ERRS[$i]}"
  if (( rc != 0 )); then
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
done

if (( FAIL_COUNT > 0 )); then
  echo "ERROR: ${FAIL_COUNT}/${N_CMDS} GPU command(s) failed." >&2
  exit 1
fi
echo "ALL ${N_CMDS} GPU COMMAND(S) SUCCEEDED."
