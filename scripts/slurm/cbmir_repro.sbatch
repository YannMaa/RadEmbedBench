#!/usr/bin/env bash
# SLURM job: full CBMIR reproduction pipeline for a single model.
#
# Submit (pilot — BiomedCLIP):
#   sbatch scripts/slurm/cbmir_repro.sbatch
#
# Submit (other models — same pipeline, swap model=):
#   sbatch --export=MODEL=rad_dino,ALL scripts/slurm/cbmir_repro.sbatch
#   sbatch --export=MODEL=medimageinsight,ALL scripts/slurm/cbmir_repro.sbatch
#
# Prerequisites on HPC:
#   - CHEXPERT_ROOT: path to CheXpert image directory (Stanford AIMI download)
#   - CBMIR_CSV_DIR: path to CBMIR split CSVs (zenodo.org/record/11196400)
#   - WANDB_API_KEY (optional)
#   - HF_TOKEN (required for gated models like rad_dino)

#SBATCH --job-name=cbmir-repro
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err

set -euo pipefail

mkdir -p results/slurm

# Model ID defaults to biomedclip (pilot); override via --export=MODEL=<name>.
MODEL="${MODEL:-biomedclip}"

PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
SIF_PATH="${SIF_PATH:-$PROJECT_ROOT/radembedbench.sif}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/data}"
RESULTS_ROOT="${RESULTS_ROOT:-$PROJECT_ROOT/results}"
CHEXPERT_ROOT="${CHEXPERT_ROOT:?Set CHEXPERT_ROOT to the CheXpert image directory}"
CBMIR_CSV_DIR="${CBMIR_CSV_DIR:?Set CBMIR_CSV_DIR to the CBMIR split CSV directory}"

if [[ ! -f "$SIF_PATH" ]]; then
    echo "ERROR: Apptainer image not found at $SIF_PATH" >&2
    echo "Build with: apptainer build $SIF_PATH apptainer.def" >&2
    exit 2
fi

echo "=========================================================="
echo " CBMIR Reproduction Run"
echo " Model:      $MODEL"
echo " CheXpert:   $CHEXPERT_ROOT"
echo " CBMIR CSVs: $CBMIR_CSV_DIR"
echo " Node:       $(hostname)"
echo "=========================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Step 1: Extract gallery (train) embeddings.
echo "--- Extracting gallery embeddings (train split) ---"
apptainer run --nv \
    --bind "$PROJECT_ROOT:/workspace" \
    --bind "$DATA_ROOT:/workspace/data" \
    --bind "$RESULTS_ROOT:/workspace/results" \
    --bind "$CHEXPERT_ROOT:/workspace/chexpert_images" \
    --bind "$CBMIR_CSV_DIR:/workspace/cbmir_splits" \
    --env "CHEXPERT_ROOT=/workspace/chexpert_images" \
    --env "CBMIR_CSV_DIR=/workspace/cbmir_splits" \
    --env "HF_TOKEN=${HF_TOKEN:-}" \
    --env "WANDB_API_KEY=${WANDB_API_KEY:-}" \
    --env "WANDB_PROJECT=${WANDB_PROJECT:-radembedbench}" \
    "$SIF_PATH" \
    /workspace/scripts/embed.py \
        model="${MODEL}" \
        data=chexpert \
        "data.split=train" \
        seed=42 \
        hydra.run.dir="results/runs/cbmir_${MODEL}_train"

# Step 2: Extract query (test) embeddings.
echo "--- Extracting query embeddings (test split) ---"
apptainer run --nv \
    --bind "$PROJECT_ROOT:/workspace" \
    --bind "$DATA_ROOT:/workspace/data" \
    --bind "$RESULTS_ROOT:/workspace/results" \
    --bind "$CHEXPERT_ROOT:/workspace/chexpert_images" \
    --bind "$CBMIR_CSV_DIR:/workspace/cbmir_splits" \
    --env "CHEXPERT_ROOT=/workspace/chexpert_images" \
    --env "CBMIR_CSV_DIR=/workspace/cbmir_splits" \
    --env "HF_TOKEN=${HF_TOKEN:-}" \
    --env "WANDB_API_KEY=${WANDB_API_KEY:-}" \
    --env "WANDB_PROJECT=${WANDB_PROJECT:-radembedbench}" \
    "$SIF_PATH" \
    /workspace/scripts/embed.py \
        model="${MODEL}" \
        data=chexpert \
        "data.split=test" \
        seed=42 \
        hydra.run.dir="results/runs/cbmir_${MODEL}_test"

# Step 3: Run CBMIR evaluation pipeline.
echo "--- Running CBMIR evaluation ---"
GALLERY_NPZ="results/runs/cbmir_${MODEL}_train/embeddings_chexpert_train.npz"
QUERY_NPZ="results/runs/cbmir_${MODEL}_test/embeddings_chexpert_test.npz"

apptainer run --nv \
    --bind "$PROJECT_ROOT:/workspace" \
    --bind "$RESULTS_ROOT:/workspace/results" \
    --env "WANDB_MODE=disabled" \
    "$SIF_PATH" \
    /workspace/scripts/run_cbmir.py \
        model="${MODEL}" \
        +experiment=cbmir_repro \
        "gallery_npz=${GALLERY_NPZ}" \
        "query_npz=${QUERY_NPZ}" \
        "eval.output_dir=results/repro/cbmir/${MODEL}"

echo "--- CBMIR reproduction complete for model=${MODEL} ---"
echo "Results: results/repro/cbmir/${MODEL}/"
