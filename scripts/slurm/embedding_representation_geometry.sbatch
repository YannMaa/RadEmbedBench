#!/usr/bin/env bash
# SLURM job: Embedding Representation Geometry metrics (formerly "Stream 1")
# on pre-extracted embeddings.
#
# Submit:
#   sbatch scripts/slurm/embedding_representation_geometry.sbatch
#   sbatch --export=MODEL=rad_dino,NPZ_PATH=results/runs/.../embeddings.npz,ALL \
#          scripts/slurm/embedding_representation_geometry.sbatch
#
# The job requires pre-extracted embeddings (.npz) in results/runs/.
# Optional: independent of, and secondary to, the CBMIR/MedFMC reproduction
# runs — only needed for the thesis's embedding-geometry analysis.

#SBATCH --job-name=embedding-representation-geometry
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err

set -euo pipefail

mkdir -p results/slurm

MODEL="${MODEL:-biomedclip}"
NPZ_PATH="${NPZ_PATH:-}"

PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
SIF_PATH="${SIF_PATH:-$PROJECT_ROOT/radembedbench.sif}"
RESULTS_ROOT="${RESULTS_ROOT:-$PROJECT_ROOT/results}"

if [[ ! -f "$SIF_PATH" ]]; then
    echo "ERROR: Apptainer image not found at $SIF_PATH" >&2
    exit 2
fi

if [[ -z "$NPZ_PATH" ]]; then
    # Default: look for the most recent embedding file for this model.
    NPZ_PATH=$(find results/runs -name "embeddings_*.npz" -path "*${MODEL}*" \
               | sort -t_ -k1 | tail -1)
    if [[ -z "$NPZ_PATH" ]]; then
        echo "ERROR: No .npz file found for model=${MODEL}. Run embed.py first." >&2
        exit 2
    fi
fi

echo "=========================================================="
echo " Embedding Representation Geometry Metrics"
echo " Model:    $MODEL"
echo " NPZ:      $NPZ_PATH"
echo " Node:     $(hostname)"
echo "=========================================================="

apptainer run \
    --bind "$PROJECT_ROOT:/workspace" \
    --bind "$RESULTS_ROOT:/workspace/results" \
    --env "WANDB_MODE=disabled" \
    "$SIF_PATH" \
    /workspace/scripts/run_intrinsic.py \
        model="${MODEL}" \
        eval=embedding_representation_geometry \
        "embeddings_npz=${NPZ_PATH}" \
        "eval.output_dir=results/embedding_representation_geometry/${MODEL}"

echo "--- Embedding Representation Geometry metrics complete for model=${MODEL} ---"
echo "Results: results/embedding_representation_geometry/${MODEL}/metrics.json"
