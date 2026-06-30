"""End-to-end CBMIR benchmark runner.

Pipeline (Denner et al. 2025 protocol):
    1. Load pre-extracted .npz embeddings (gallery + query splits).
    2. Apply L2 normalization (RETRIEVAL pipeline — no centering).
    3. Build FAISS IndexFlatIP over gallery embeddings.
    4. Evaluate P@k (micro + macro) for k in [1, 3, 5, 10].
    5. Run kNN classification and linear probe evaluation.
    6. Run index-size ablation.
    7. Write results to results/repro/cbmir/{model_id}/.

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

from radembedbench.benchmarks.cbmir.evaluate import (
    index_size_ablation,
    knn_classify,
    linear_probe_eval,
    precision_at_k,
)
from radembedbench.benchmarks.cbmir.index import CosineIndex
from radembedbench.preprocessing import Pipeline, preprocess

log = logging.getLogger(__name__)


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
    gallery_data = np.load(gallery_npz)
    gallery_emb = gallery_data["embeddings"].astype(np.float32)
    gallery_labels = gallery_data["labels"].astype(np.int64)

    log.info("Loading query embeddings from %s", query_npz)
    query_data = np.load(query_npz)
    query_emb = query_data["embeddings"].astype(np.float32)
    query_labels = query_data["labels"].astype(np.int64)

    # Apply RETRIEVAL preprocessing: L2 normalize only (Denner et al. protocol).
    log.info("Applying RETRIEVAL preprocessing (L2 normalize)")
    gallery_emb = preprocess(gallery_emb, Pipeline.RETRIEVAL)
    query_emb = preprocess(query_emb, Pipeline.RETRIEVAL)

    log.info("Gallery: %d samples | Query: %d samples | Dim: %d",
             len(gallery_emb), len(query_emb), gallery_emb.shape[1])

    results: dict = {"model": cfg.model.name}

    # --- P@k evaluation ---
    k_max = max(cfg.eval.get("k_values", [1, 3, 5, 10]))
    log.info("Building FAISS index and retrieving top-%d", k_max)
    index = CosineIndex.from_embeddings(gallery_emb)
    _, top_indices = index.query(query_emb, k=k_max)
    retrieved_labels = gallery_labels[top_indices]

    results["precision_at_k"] = {}
    for k in cfg.eval.get("k_values", [1, 3, 5, 10]):
        p_at_k = precision_at_k(retrieved_labels, query_labels, k=k)
        results["precision_at_k"][f"p_at_{k}"] = p_at_k
        log.info("P@%d — micro=%.4f, macro=%.4f", k, p_at_k["micro"], p_at_k["macro"])

    # --- kNN classification ---
    log.info("Running kNN classification (k=%d)", cfg.eval.get("knn_k", 5))
    knn_result = knn_classify(
        gallery_emb, gallery_labels, query_emb, query_labels,
        k=cfg.eval.get("knn_k", 5)
    )
    results["knn"] = knn_result
    log.info("kNN — F1=%.4f, AURPC=%.4f", knn_result["f1_macro"], knn_result["aurpc"])

    # --- Linear probe ---
    log.info("Running linear probe evaluation")
    probe_result = linear_probe_eval(gallery_emb, gallery_labels, query_emb, query_labels)
    results["linear_probe"] = probe_result
    log.info("Linear probe — F1=%.4f, AURPC=%.4f",
             probe_result["f1_macro"], probe_result["aurpc"])

    # --- Index-size ablation ---
    ablation_sizes = cfg.eval.get("ablation_sizes", [5, 20, 100, 500])
    log.info("Running index-size ablation (sizes=%s)", ablation_sizes)
    ablation = index_size_ablation(
        gallery_emb, gallery_labels, query_emb, query_labels, sizes=ablation_sizes
    )
    results["ablation"] = {str(k): v for k, v in ablation.items()}

    # --- Write outputs ---
    output_dir = Path(cfg.eval.get("output_dir", f"results/repro/cbmir/{cfg.model.name}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Write P@k results.
    p_at_k_path = output_dir / "pAtK.json"
    with open(p_at_k_path, "w") as f:
        json.dump(results["precision_at_k"], f, indent=2)
    log.info("Wrote P@k results to %s", p_at_k_path)

    # Write kNN results.
    knn_path = output_dir / "knn_aurpc.json"
    with open(knn_path, "w") as f:
        json.dump(results["knn"], f, indent=2)

    # Write linear probe results.
    probe_path = output_dir / "linear_probe.json"
    with open(probe_path, "w") as f:
        json.dump(results["linear_probe"], f, indent=2)

    # Write ablation results.
    ablation_path = output_dir / "ablation.json"
    with open(ablation_path, "w") as f:
        json.dump(results["ablation"], f, indent=2)

    log.info("CBMIR evaluation complete. Results written to %s", output_dir)


if __name__ == "__main__":
    main()
