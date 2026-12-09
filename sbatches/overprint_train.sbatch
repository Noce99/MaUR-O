#!/usr/bin/env bash
#SBATCH --job-name=mauro_overprint
#SBATCH --account=naiss2026-4-1650-gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=sbatches/logs/%x-%j.out
#SBATCH --error=sbatches/logs/%x-%j.out
#
# Train the overprint network (`mauro net overprint train`, overprint/has_course
# 0.1) on a GH200 node: is a course printed on this map? The dataset is the
# folder OrMaI's overprint-v1.zip unpacks to.
# Build first, on a GPU node -- they are aarch64, the login node is x86_64,
# so the binary must be built there -- then submit from the repo root (the
# log path below is relative to the directory you submit from; the script
# itself finds the repo root):
#   srun -A naiss2026-4-1650-gpu -p gpu --gpus=1 -c 32 -t 01:00:00 \
#       bash -lc 'cargo build --release --features cuda'
#   sbatch sbatches/overprint_train.sbatch
#
# Extra arguments go to `mauro net overprint train`, after the ones below, e.g.
#   sbatch sbatches/overprint_train.sbatch --epochs 60 --batch-pixels 12000000
#   sbatch --time=01:00:00 sbatches/overprint_train.sbatch --epochs 1   # smoke run
#
# A GH200's memory takes larger batches than the defaults (6M pixels, sized
# for a 16 GB card), but no batch may pass 8M pixels: past that, burn's CUDA
# matmul asks for more blocks than a grid holds. --max-pixels larger than 5M
# needs --batch-pixels at least as large.
#
# DATASET and TRAININGS can be overridden from the environment:
#   DATASET=/path/to/overprint-v1 sbatch sbatches/overprint_train.sbatch
#
# The run goes through `mauro job run`, which makes it a job of the terminal
# interface's: open `mauro` on the login node and it is in the jobs panel,
# its metrics drawn live (the job folder is under ~/.local/state/mauro/jobs,
# on the home directory the nodes share; MAURO_JOBS_DIR moves it). Pause and
# stop work from there too; a paused job keeps its GPU allocation.

DATASET=${DATASET:-/home/enrico/shared/MaUR-O/dataset/overprint-v1}
TRAININGS=${TRAININGS:-trainings}

# Slurm runs a copy of this script from its spool directory, so find the repo
# from where the job was submitted: the nearest directory up with Cargo.toml.
ROOT=${SLURM_SUBMIT_DIR:-$PWD}
while [[ "${ROOT}" != / && ! -f "${ROOT}/Cargo.toml" ]]; do
    ROOT=$(dirname "${ROOT}")
done
if [[ ! -f "${ROOT}/Cargo.toml" ]]; then
    echo "error: no MaUR-O checkout at or above ${SLURM_SUBMIT_DIR:-$PWD}" >&2
    exit 1
fi
cd "${ROOT}" || exit 1

# The node's /usr/local/cuda has no nvvm/libdevice: without this toolkit the
# CUDA kernels fail to compile, burn's matmul autotune falls back to its naive
# kernel and panics with "Cube count too big". The buildenv module does not
# set CUDA_PATH itself. Loaded before `set -u`: Lmod's module() can trip on
# unset variables.
module load GPU/buildenv-gcccuda/2026.03-cu13.0
export CUDA_PATH=/software/sse2/el9_gh200/manual/CUDA/13.0.3_580.126.20

set -euo pipefail

# Built with CARGO_BUILD_TARGET set to the node's triple (see ~/.bashrc), so
# each architecture's binary has its own folder in the shared checkout.
MAURO=./target/$(uname -m)-unknown-linux-gnu/release/mauro
if [[ ! -x "${MAURO}" ]]; then
    echo "error: ${MAURO} not found; build it on a GPU node first (see the top of this script)" >&2
    exit 1
fi
if [[ ! -f "${CUDA_PATH}/nvvm/libdevice/libdevice.10.bc" ]]; then
    echo "error: no libdevice under CUDA_PATH=${CUDA_PATH}" >&2
    exit 1
fi

echo "[job] ${SLURM_JOB_ID} on $(hostname) | GPU: ${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Slurm exposes the one GPU it gives the job as device 0.
"${MAURO}" job run -- net overprint train --gpu 0 \
    "${DATASET}" "${TRAININGS}" \
    "$@"
