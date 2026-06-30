#!/usr/bin/env bash
# SLURM job: full MedFMC reproduction pipeline (Meta-Baseline shot curve).
#
# Submit (pilot — BiomedCLIP):
#   sbatch scripts/slurm/medfmc_repro.sbatch
#
# Submit (other models — same pipeline, swap model=):
#   sbatch --export=MODEL=rad_dino,ALL scripts/slurm/medfmc_repro.sbatch
#   sbatch --export=MODEL=medimageinsight,ALL scripts/slurm/medfmc_repro.sbatch
#
# Prerequisites on HPC:
#   - MEDFMC_ROOT: path to NIH ChestX-ray14 image directory
#   - MEDFMC_SPLIT: path to train_20.txt (or other split file)
#   - HF_TOKEN (required for gated models like rad_dino)

#SBATCH --job-name=medfmc-repro
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err

set -euo pipefail

mkdir -p results/slurm

MODEL="${MODEL:-biomedclip}"

PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
SIF_PATH="${SIF_PATH:-$PROJECT_ROOT/radembedbench.sif}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
RESULTS_ROOT="${RESULTS_ROOT:-$PROJECT_ROOT/results}"
MEDFMC_ROOT="${MEDFMC_ROOT:?Set MEDFMC_ROOT to the NIH ChestX-ray14 image directory}"
MEDFMC_SPLIT="${MEDFMC_SPLIT:?Set MEDFMC_SPLIT to the MedFMC split .txt file path}"

if [[ ! -f "$SIF_PATH" ]]; then
    echo "ERROR: Apptainer image not found at $SIF_PATH" >&2
    exit 2
fi

echo "=========================================================="
echo " MedFMC Reproduction Run (Meta-Baseline)"
echo " Model:    $MODEL"
echo " Data:     $MEDFMC_ROOT"
echo " Split:    $MEDFMC_SPLIT"
echo " Node:     $(hostname)"
echo "=========================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Step 1: Extract embeddings for the full training set.
echo "--- Extracting MedFMC ChestDR embeddings ---"
apptainer run --nv \
    --bind "$PROJECT_ROOT:/workspace" \
    --bind "$DATA_ROOT:/workspace/data" \
    --bind "$RESULTS_ROOT:/workspace/results" \
    --bind "$MEDFMC_ROOT:/workspace/medfmc_images" \
    --env "MEDFMC_ROOT=/workspace/medfmc_images" \
    --env "MEDFMC_SPLIT=${MEDFMC_SPLIT}" \
    --env "HF_TOKEN=${HF_TOKEN:-}" \
    --env "WANDB_API_KEY=${WANDB_API_KEY:-}" \
    --env "WANDB_PROJECT=${WANDB_PROJECT:-radembedbench}" \
    "$SIF_PATH" \
    /workspace/scripts/embed.py \
        model="${MODEL}" \
        data=medfmc_chest \
        seed=42 \
        hydra.run.dir="results/runs/medfmc_${MODEL}_train"

# Step 2: Run Meta-Baseline shot-curve evaluation.
echo "--- Running Meta-Baseline shot-curve evaluation ---"
EMBEDDINGS_NPZ="results/runs/medfmc_${MODEL}_train/embeddings_medfmc_chest_train.npz"

apptainer run --nv \
    --bind "$PROJECT_ROOT:/workspace" \
    --bind "$RESULTS_ROOT:/workspace/results" \
    --env "WANDB_MODE=disabled" \
    "$SIF_PATH" \
    /workspace/scripts/run_medfmc.py \
        model="${MODEL}" \
        +experiment=medfmc_repro \
        "embeddings_npz=${EMBEDDINGS_NPZ}" \
        "eval.output_dir=results/repro/medfmc/${MODEL}"

echo "--- MedFMC reproduction complete for model=${MODEL} ---"
echo "Results: results/repro/medfmc/${MODEL}/shot_curve.json"
