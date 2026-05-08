#!/usr/bin/env bash
# 1-minute SLURM smoke job: prints nvidia-smi inside the Apptainer image and
# runs the dummy-model smoke experiment so we can verify HPC plumbing before
# launching real sweeps.
#
# Submit: sbatch scripts/slurm/smoke.sbatch

#SBATCH --job-name=rad-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=results/slurm/%x-%j.out
#SBATCH --error=results/slurm/%x-%j.err

set -euo pipefail
mkdir -p results/slurm

PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
SIF_PATH="${SIF_PATH:-$PROJECT_ROOT/radembedbench.sif}"

echo "Host:       $(hostname)"
echo "Apptainer:  $(apptainer --version)"
echo
echo "===== nvidia-smi (host) ====="
nvidia-smi || echo "nvidia-smi not available on this host"
echo

if [[ ! -f "$SIF_PATH" ]]; then
    echo "WARN: $SIF_PATH not found, running smoke without container."
    python scripts/embed.py +experiment=smoke
else
    echo "===== nvidia-smi (inside container) ====="
    apptainer exec --nv "$SIF_PATH" nvidia-smi || true
    echo
    echo "===== smoke run ====="
    apptainer run --nv \
        --bind "$PROJECT_ROOT:/workspace" \
        --env  "RADEMBEDBENCH_ROOT=/workspace" \
        "$SIF_PATH" \
        /workspace/scripts/embed.py +experiment=smoke
fi
