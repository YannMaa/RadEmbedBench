#!/usr/bin/env bash
# SLURM array job for Hydra multirun sweeps.
#
# Example: extract embeddings for 4 models on MIMIC-CXR train split, 3 seeds each:
#   sbatch --array=0-11 scripts/slurm/sweep.sbatch \
#       model=dummy,rad_dino,medimageinsight,biomedclip \
#       seed=0,1,2 \
#       data=mimic_cxr
#
# The Hydra `--multirun` (`-m`) flag is added automatically inside the script.

#SBATCH --job-name=rad-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm/%x-%A_%a.out
#SBATCH --error=results/slurm/%x-%A_%a.err

set -euo pipefail
mkdir -p results/slurm

PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
SIF_PATH="${SIF_PATH:-$PROJECT_ROOT/radembedbench.sif}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
RESULTS_ROOT="${RESULTS_ROOT:-$PROJECT_ROOT/results}"

if [[ ! -f "$SIF_PATH" ]]; then
    echo "ERROR: Apptainer image not found at $SIF_PATH" >&2
    exit 2
fi

# Pin sweep id to the SLURM array task so that hydra subdirs do not collide.
SWEEP_TAG="array_${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}"

echo "Sweep tag:   $SWEEP_TAG"
echo "Hydra args:  -m $*"

apptainer run --nv \
    --bind "$PROJECT_ROOT:/workspace" \
    --bind "$DATA_ROOT:/workspace/data" \
    --bind "$RESULTS_ROOT:/workspace/results" \
    --env  "RADEMBEDBENCH_ROOT=/workspace" \
    --env  "WANDB_PROJECT=${WANDB_PROJECT:-radembedbench}" \
    --env  "WANDB_API_KEY=${WANDB_API_KEY:-}" \
    --env  "HF_TOKEN=${HF_TOKEN:-}" \
    "$SIF_PATH" \
    /workspace/scripts/embed.py -m \
        "run.tags=[phase2,sweep,$SWEEP_TAG]" \
        "$@"
