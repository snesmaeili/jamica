#!/bin/bash
#SBATCH --job-name=jamica_fir_mig
#SBATCH --account=CHANGE_ME_ACCOUNT
# #SBATCH --partition=CHANGE_ME_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Single-MIG-slice H100 SLURM launcher template (e.g., fir).
#
# Override SLURM directives on the command line when submitting:
#   sbatch --account=<your_account> \
#          --output=/path/to/logs/%x_%j.out \
#          --error=/path/to/logs/%x_%j.err \
#          --export=ALL,JAMICA_WORK_DIR=/path/to/work,JAMICA_VENV_DIR=/path/to/.venv \
#          scripts/gpu_validation/submit_fir_mig.sh \
#          python /path/to/repo/scripts/gpu_validation/run_task1_tf32_gpu.py \
#            --build main=/path/to/src/main \
#            --build branch=/path/to/src/branch \
#            --data /path/to/data/ds004505_sub01_eeg.npy \
#            --out /path/to/results/task1_run

set -euo pipefail

# --- Configurable variables (override via environment or edit below) ---
SLURM_ACCOUNT="${JAMICA_SLURM_ACCOUNT:-CHANGE_ME_ACCOUNT}"
SLURM_PARTITION="${JAMICA_SLURM_PARTITION:-}"
WORK_DIR="${JAMICA_WORK_DIR:-${PWD}}"
VENV_DIR="${JAMICA_VENV_DIR:-${WORK_DIR}/.venv}"
CACHE_DIR="${JAMICA_CACHE_DIR:-${WORK_DIR}/cache}"
TMP_ROOT="${JAMICA_TMP_DIR:-${WORK_DIR}/tmp}"
STDENV_MODULE="${JAMICA_STDENV_MODULE:-StdEnv/2023}"
PYTHON_MODULE="${JAMICA_PYTHON_MODULE:-python/3.11}"
CUDA_MODULE="${JAMICA_CUDA_MODULE:-cuda/12.9}"

if (( $# < 1 )); then
  echo "Usage: sbatch [sbatch-opts] $0 <command> [args...]" >&2
  exit 2
fi

mkdir -p \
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

echo "=== Single-MIG GPU Preflight ==="
date
hostname
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-local} SLURM_JOB_NAME=${SLURM_JOB_NAME:-jamica_fir_mig}"
echo "ACCOUNT_HINT=${SLURM_ACCOUNT} PARTITION_HINT=${SLURM_PARTITION:-default}"
echo "WORK_DIR=${WORK_DIR} VENV_DIR=${VENV_DIR} TMPDIR=${TMPDIR}"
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

echo "=== Launching command ==="
printf ' %q' "$@"
echo
"$@"
