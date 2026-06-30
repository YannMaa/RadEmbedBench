"""End-to-end MedFMC benchmark runner (Meta-Baseline few-shot).

Pipeline (Wang et al. 2023 protocol, Meta-Baseline adaptation):
    1. Load pre-extracted .npz embeddings (train set with patient IDs).
    2. For each shot count {1, 5, 10} × 10 random repeats:
        a. Sample patient-disjoint support set.
        b. Compute L2-normalized class centroids.
        c. Classify query set via cosine similarity to centroids.
        d. Compute mAP and per-class AUC.
    3. Write shot curve JSON to results/repro/medfmc/{model_id}/.

Usage (local, with dummy embeddings):
    uv run python scripts/run_medfmc.py \
        embeddings_npz=results/runs/.../embeddings_train.npz \
        model.name=biomedclip

Usage (HPC, after embed.py has run):
    sbatch scripts/slurm/medfmc_repro.sbatch
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from radembedbench.benchmarks.medfmc.few_shot import run_shot_curve

log = logging.getLogger(__name__)


def main() -> None:
    """Hydra-managed entry point (see @hydra.main decorator below)."""
    _run()


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def _run(cfg: DictConfig) -> None:
    """Execute the full MedFMC Meta-Baseline shot-curve evaluation."""

    embeddings_npz = Path(cfg.get("embeddings_npz", ""))

    if not embeddings_npz.exists():
        log.error(
            "Embeddings .npz not found: %s. "
            "Run scripts/embed.py first to extract embeddings.",
            embeddings_npz,
        )
        raise FileNotFoundError("Embedding .npz file required — run embed.py first.")

    log.info("Loading embeddings from %s", embeddings_npz)
    data = np.load(embeddings_npz, allow_pickle=True)
    embeddings = data["embeddings"].astype(np.float32)

    # Labels must be a (N, 19) multi-label binary matrix.
    labels = data["labels"].astype(np.float32)
    if labels.ndim == 1:
        # Handle flat integer labels by converting to one-hot (for older exports).
        n_classes = int(labels.max()) + 1
        labels_onehot = np.zeros((len(labels), n_classes), dtype=np.float32)
        labels_onehot[np.arange(len(labels)), labels.astype(int)] = 1.0
        labels = labels_onehot

    # Patient IDs are stored as a UTF-8 string array in the .npz.
    patient_ids: list[str] = []
    if "patient_ids" in data:
        patient_ids = list(data["patient_ids"])
    else:
        # Fallback: use integer indices as patient IDs (no patient-disjoint guarantee).
        log.warning(
            "No 'patient_ids' key found in .npz. "
            "Using index-based IDs (patient-disjoint split not guaranteed)."
        )
        patient_ids = [str(i) for i in range(len(embeddings))]

    shot_counts: list[int] = list(cfg.eval.get("shot_counts", [1, 5, 10]))
    n_repeats: int = int(cfg.eval.get("n_repeats", 10))
    seed: int = int(cfg.get("seed", 42))

    log.info(
        "Running Meta-Baseline shot curve: shots=%s, repeats=%d, n_samples=%d",
        shot_counts, n_repeats, len(embeddings),
    )

    results = run_shot_curve(
        embeddings=embeddings,
        labels=labels,
        patient_ids=patient_ids,
        shot_counts=shot_counts,
        n_repeats=n_repeats,
        seed=seed,
    )

    # Log summary.
    for n_shot in shot_counts:
        key = str(n_shot)
        if key in results:
            log.info(
                "%d-shot mAP: %.4f ± %.4f",
                n_shot, results[key]["map_mean"], results[key]["map_std"],
            )

    # --- Write output ---
    output_dir = Path(cfg.eval.get("output_dir", f"results/repro/medfmc/{cfg.model.name}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    shot_curve_path = output_dir / "shot_curve.json"
    with open(shot_curve_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info("MedFMC evaluation complete. Shot curve written to %s", shot_curve_path)


if __name__ == "__main__":
    main()
