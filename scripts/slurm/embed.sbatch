#!/usr/bin/env bash
# SLURM job for a single embedding-extraction run inside the Apptainer image.
#
# Submit:
#   sbatch scripts/slurm/embed.sbatch model=rad_dino data=mimic_cxr seed=0
#
# All trailing args are forwarded to scripts/embed.py as Hydra overrides.

#SBATCH --job-name=rad-embed
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err

set -euo pipefail

mkdir -p results/slurm

PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
SIF_PATH="${SIF_PATH:-$PROJECT_ROOT/radembedbench.sif}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
RESULTS_ROOT="${RESULTS_ROOT:-$PROJECT_ROOT/results}"

if [[ ! -f "$SIF_PATH" ]]; then
    echo "ERROR: Apptainer image not found at $SIF_PATH" >&2
    echo "Build with: apptainer build $SIF_PATH apptainer.def" >&2
    exit 2
fi

echo "Host:        $(hostname)"
echo "GPU(s):"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "Apptainer:   $(apptainer --version)"
echo "Image:       $SIF_PATH"
echo "Hydra args:  $*"

apptainer run --nv \
    --bind "$PROJECT_ROOT:/workspace" \
    --bind "$DATA_ROOT:/workspace/data" \
    --bind "$RESULTS_ROOT:/workspace/results" \
    --env  "RADEMBEDBENCH_ROOT=/workspace" \
    --env  "WANDB_PROJECT=${WANDB_PROJECT:-radembedbench}" \
    --env  "WANDB_API_KEY=${WANDB_API_KEY:-}" \
    --env  "HF_TOKEN=${HF_TOKEN:-}" \
    "$SIF_PATH" \
    /workspace/scripts/embed.py "$@"
