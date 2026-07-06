"""End-to-end CBMIR benchmark runner — I/O + Hydra glue only.

Pipeline (Denner et al. 2025 protocol):
    1. Load pre-extracted .npz embeddings (gallery + query splits).
    2. Apply L2 normalization (RETRIEVAL pipeline — no centering).
    3. Delegate all metric computation to
       ``radembedbench.benchmarks.cbmir.run.run_cbmir_pipeline``.
    4. Write results to results/repro/cbmir/{model_id}/.

Usage (local, with dummy embeddings):
    uv run python scripts/run_cbmir.py \
        gallery_npz=results/runs/.../embeddings_train.npz \
        query_npz=results/runs/.../embeddings_test.npz \
        model.name=biomedclip

Usage (HPC, after embed.py has run):
    sbatch scripts/slurm/cbmir_repro.sbatch
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from radembedbench.benchmarks.cbmir.run import run_cbmir_pipeline
from radembedbench.preprocessing import Pipeline, preprocess

log = logging.getLogger(__name__)


def _labels_to_int(labels: np.ndarray) -> np.ndarray:
    """Project the canonical (N, n_label_names) label matrix to a single-label
    integer class array via argmax — CBMIR/CheXpert samples are single-label
    by construction (see ``CheXpertCBMIR``'s single-label filter)."""
    labels = np.asarray(labels)
    if labels.ndim == 2:
        return labels.argmax(axis=1).astype(np.int64)
    return labels.astype(np.int64)


def main() -> None:
    """Hydra-managed entry point (see @hydra.main decorator below)."""
    _run()


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def _run(cfg: DictConfig) -> None:
    """Execute the full CBMIR evaluation pipeline."""

    # Resolve embedding file paths from config or CLI overrides.
    gallery_npz = Path(cfg.get("gallery_npz", ""))
    query_npz = Path(cfg.get("query_npz", ""))

    if not gallery_npz.exists() or not query_npz.exists():
        log.error(
            "Gallery or query .npz not found. "
            "Run scripts/embed.py first to extract embeddings. "
            "gallery_npz=%s, query_npz=%s",
            gallery_npz,
            query_npz,
        )
        raise FileNotFoundError("Embedding .npz files required — run embed.py first.")

    log.info("Loading gallery embeddings from %s", gallery_npz)
    gallery_data = np.load(gallery_npz, allow_pickle=True)
    gallery_emb = gallery_data["embeddings"].astype(np.float32)
    gallery_labels = _labels_to_int(gallery_data["labels"])

    log.info("Loading query embeddings from %s", query_npz)
    query_data = np.load(query_npz, allow_pickle=True)
    query_emb = query_data["embeddings"].astype(np.float32)
    query_labels = _labels_to_int(query_data["labels"])

    # Apply RETRIEVAL preprocessing: L2 normalize only (Denner et al. protocol).
    log.info("Applying RETRIEVAL preprocessing (L2 normalize)")
    gallery_emb = preprocess(gallery_emb, Pipeline.RETRIEVAL)
    query_emb = preprocess(query_emb, Pipeline.RETRIEVAL)

    results = run_cbmir_pipeline(
        gallery_emb,
        gallery_labels,
        query_emb,
        query_labels,
        k_values=list(cfg.eval.get("k_values", [1, 3, 5, 10])),
        knn_k=int(cfg.eval.get("knn_k", 5)),
        ablation_sizes=list(cfg.eval.get("ablation_sizes", [5, 20, 100, 500])),
    )
    results["model"] = cfg.model.name

    # --- Write outputs ---
    output_dir = Path(cfg.eval.get("output_dir", f"results/repro/cbmir/{cfg.model.name}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    p_at_k_path = output_dir / "pAtK.json"
    with open(p_at_k_path, "w") as f:
        json.dump(results["precision_at_k"], f, indent=2)
    log.info("Wrote P@k results to %s", p_at_k_path)

    knn_path = output_dir / "knn_aurpc.json"
    with open(knn_path, "w") as f:
        json.dump(results["knn"], f, indent=2)

    probe_path = output_dir / "linear_probe.json"
    with open(probe_path, "w") as f:
        json.dump(results["linear_probe"], f, indent=2)

    ablation_path = output_dir / "ablation.json"
    with open(ablation_path, "w") as f:
        json.dump(results["ablation"], f, indent=2)

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    log.info("CBMIR evaluation complete. Results written to %s", output_dir)


if __name__ == "__main__":
    main()
