"""End-to-end MedFMC benchmark runner (Meta-Baseline few-shot) — I/O + Hydra glue only.

Pipeline (Wang et al. 2023 protocol, Meta-Baseline adaptation):
    1. Load two pre-extracted .npz embedding files: the train/support pool
       (with patient IDs) and the fixed official test/query split.
    2. Delegate the shot-curve evaluation to
       ``radembedbench.benchmarks.medfmc.run.run_medfmc_pipeline``.
    3. Write shot curve JSON to results/repro/medfmc/{model_id}/.

Usage (local, with dummy embeddings):
    uv run python scripts/run_medfmc.py \
        train_npz=results/runs/.../embeddings_medfmc_chest_train.npz \
        test_npz=results/runs/.../embeddings_medfmc_chest_test.npz \
        model.name=biomedclip

Usage (HPC, after embed.py has run for BOTH splits):
    sbatch scripts/slurm/medfmc_repro.sbatch
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from radembedbench.benchmarks.medfmc.run import run_medfmc_pipeline

log = logging.getLogger(__name__)


def _labels_to_matrix(labels: np.ndarray) -> np.ndarray:
    """Ensure a (N, n_classes) float32 multi-label matrix.

    Handles older single-column integer exports by one-hot encoding them;
    the canonical schema (post-refactor) already stores a 2D matrix aligned
    to ``label_names``, so this is a backward-compatibility fallback only.
    """
    labels = np.asarray(labels)
    if labels.ndim == 1:
        n_classes = int(labels.max()) + 1
        onehot = np.zeros((len(labels), n_classes), dtype=np.float32)
        onehot[np.arange(len(labels)), labels.astype(int)] = 1.0
        return onehot
    return labels.astype(np.float32)


def _load_patient_ids(data: np.lib.npyio.NpzFile, n_samples: int) -> list[str]:
    if "patient_ids" in data:
        return [str(pid) for pid in data["patient_ids"]]
    log.warning(
        "No 'patient_ids' key found in .npz. "
        "Using index-based IDs (patient-disjoint split not guaranteed)."
    )
    return [str(i) for i in range(n_samples)]


def main() -> None:
    """Hydra-managed entry point (see @hydra.main decorator below)."""
    _run()


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def _run(cfg: DictConfig) -> None:
    """Execute the full MedFMC Meta-Baseline shot-curve evaluation."""

    train_npz = Path(cfg.get("train_npz", ""))
    test_npz = Path(cfg.get("test_npz", ""))

    if not train_npz.exists() or not test_npz.exists():
        log.error(
            "Train or test .npz not found. Run scripts/embed.py for BOTH the "
            "train (support pool) and test (official query set) splits first. "
            "train_npz=%s, test_npz=%s",
            train_npz,
            test_npz,
        )
        raise FileNotFoundError(
            "Two embedding .npz files required (train_npz, test_npz) — run embed.py "
            "twice, once with data=medfmc_chest and once with data=medfmc_chest_test."
        )

    log.info("Loading train (support pool) embeddings from %s", train_npz)
    train_data = np.load(train_npz, allow_pickle=True)
    train_embeddings = train_data["embeddings"].astype(np.float32)
    train_labels = _labels_to_matrix(train_data["labels"])
    train_patient_ids = _load_patient_ids(train_data, len(train_embeddings))

    log.info("Loading test (fixed query set) embeddings from %s", test_npz)
    test_data = np.load(test_npz, allow_pickle=True)
    test_embeddings = test_data["embeddings"].astype(np.float32)
    test_labels = _labels_to_matrix(test_data["labels"])

    shot_counts: list[int] = list(cfg.eval.get("shot_counts", [1, 5, 10]))
    n_repeats: int = int(cfg.eval.get("n_repeats", 10))
    seed: int = int(cfg.eval.get("seed", cfg.get("seed", 42)))

    results = run_medfmc_pipeline(
        train_embeddings,
        train_labels,
        train_patient_ids,
        test_embeddings,
        test_labels,
        shot_counts=shot_counts,
        n_repeats=n_repeats,
        seed=seed,
    )
    results["model"] = cfg.model.name

    # --- Write output ---
    output_dir = Path(cfg.eval.get("output_dir", f"results/repro/medfmc/{cfg.model.name}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    shot_curve_path = output_dir / "shot_curve.json"
    with open(shot_curve_path, "w") as f:
        json.dump(results["shot_curve"], f, indent=2)

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    log.info("MedFMC evaluation complete. Shot curve written to %s", shot_curve_path)


if __name__ == "__main__":
    main()
