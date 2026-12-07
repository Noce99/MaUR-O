#!/usr/bin/env bash
#SBATCH --job-name=mauro_photo_train
#SBATCH --account=naiss2026-4-1650-gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=sbatch/logs/%x-%j.out
#SBATCH --error=sbatch/logs/%x-%j.out
#
# Train the photo network (`mauro net photo train`) on a GH200 node.
# Build first, then submit from the repo root:
#   cargo build --release
#   sbatch sbatch/photo_train.sbatch
#
# Extra arguments go to `mauro net photo train`, after the ones below, e.g.
#   sbatch sbatch/photo_train.sbatch --epochs 50 --batch-size 16
#   sbatch --time=01:00:00 sbatch/photo_train.sbatch --epochs 1   # smoke run
#
# DATASET, WEIGHTS and TRAININGS can be overridden from the environment:
#   DATASET=/path/to/frames sbatch sbatch/photo_train.sbatch

DATASET=${DATASET:-/home/enrico/shared/MaUR-O/dataset/aereo_to_map/issprom_10000}
WEIGHTS=${WEIGHTS:-resnet34.safetensors}
TRAININGS=${TRAININGS:-trainings}

cd "${SLURM_SUBMIT_DIR}" || exit 1

# The node's /usr/local/cuda has no nvvm/libdevice: without this toolkit the
# CUDA kernels fail to compile, burn's matmul autotune falls back to its naive
# kernel and panics with "Cube count too big". The buildenv module does not
# set CUDA_PATH itself. Loaded before `set -u`: Lmod's module() can trip on
# unset variables.
module load GPU/buildenv-gcccuda/2026.03-cu13.0
export CUDA_PATH=/software/sse2/el9_gh200/manual/CUDA/13.0.3_580.126.20

set -euo pipefail

MAURO=./target/release/mauro
if [[ ! -x "${MAURO}" ]]; then
    echo "error: ${MAURO} not found; run 'cargo build --release' first" >&2
    exit 1
fi
if [[ ! -f "${CUDA_PATH}/nvvm/libdevice/libdevice.10.bc" ]]; then
    echo "error: no libdevice under CUDA_PATH=${CUDA_PATH}" >&2
    exit 1
fi

echo "[job] ${SLURM_JOB_ID} on $(hostname) | GPU: ${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Slurm exposes the one GPU it gives the job as device 0.
"${MAURO}" net photo train --gpu 0 \
    --backbone-weights "${WEIGHTS}" \
    "${DATASET}" "${TRAININGS}" \
    "$@"
