#!/usr/bin/env bash
#SBATCH --job-name=mauro_photo_osm
#SBATCH --account=naiss2026-4-1650-gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=sbatches/logs/%x-%j.out
#SBATCH --error=sbatches/logs/%x-%j.out
#
# Train the photo network with OpenStreetMap beside the photo (resnet_unet
# 0.4, mds/PhotoOsm.md) on a GH200 node, on the dataset whose frames have
# several photos each and osm-classi.png: a light OpenStreetMap branch added
# to the photo's features at every size, OpenStreetMap or the photo switched
# off now and then, OpenStreetMap spoilt, validation in three modes (both,
# photo alone, OpenStreetMap alone), osm_baseline.json before the run and
# scores_by_source.csv after it.
# Build first, on a GPU node -- they are aarch64, the login node is x86_64,
# so the binary must be built there -- then submit from the repo root (the
# log path below is relative to the directory you submit from; the script
# itself finds the repo root):
#   srun -A naiss2026-4-1650-gpu -p gpu --gpus=1 -c 32 -t 01:00:00 \
#       bash -lc 'cargo build --release --features cuda'
#   sbatch sbatches/photo_train_osm.sbatch                     # from ImageNet
#   WARM=trainings/PhotoUNet_2026_12_08__10_42_17 \
#       sbatch sbatches/photo_train_osm.sbatch                 # from a photo-only run
#
# WARM is a run whose network is this one's (backbone, full channels,
# decoder, pyramid, classes): its best weights replace the ImageNet ones, and
# a photo-only run gets a new OpenStreetMap branch which changes nothing until
# it learns.
#
# Extra arguments go to `mauro net photo train`, after the ones below, e.g.
#   sbatch --time=04:00:00 sbatches/photo_train_osm.sbatch --epochs 5    # short run
#   sbatch sbatches/photo_train_osm.sbatch --source-weight google=0.5
#   sbatch sbatches/photo_train_osm.sbatch --no-osm                     # photo only, same data
#
# DATASET, WEIGHTS, WARM and TRAININGS can be overridden from the environment:
#   DATASET=/path/to/frames sbatch sbatches/photo_train_osm.sbatch
#
# The run goes through `mauro job run`, which makes it a job of the terminal
# interface's: open `mauro` on the login node and it is in the jobs panel,
# its metrics drawn live (the job folder is under ~/.local/state/mauro/jobs,
# on the home directory the nodes share; MAURO_JOBS_DIR moves it). Pause and
# stop work from there too; a paused job keeps its GPU allocation.

DATASET=${DATASET:-/home/enrico/shared/MaUR-O/dataset/aereo_to_map/issprom_10000_osm}
WEIGHTS=${WEIGHTS:-resnet34.safetensors}
TRAININGS=${TRAININGS:-trainings}
WARM=${WARM:-}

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
if [[ -n "${WARM}" ]]; then
    START=(--warm-start "${WARM}")
    echo "[job] warm start from ${WARM}"
else
    START=(--backbone-weights "${WEIGHTS}")
fi
"${MAURO}" job run -- net photo train --gpu 0 \
    "${START[@]}" \
    --full-channels 32 \
    "${DATASET}" "${TRAININGS}" \
    "$@"
