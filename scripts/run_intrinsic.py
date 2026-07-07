"""End-to-end intrinsic geometry metrics runner — Embedding Representation Geometry.

(This track was previously called "Stream 1"; renamed for clarity. It is
optional and independent of the CBMIR / MedFMC reproduction pipelines —
run it only when you want geometry analysis for the thesis.)

Pipeline:
    1. Load pre-extracted .npz embeddings.
    2. Apply GEOMETRY preprocessing: center (+ optional ABTT).
    3. Compute all configured geometry metrics.
    4. Write results to results/embedding_representation_geometry/{model_id}/metrics.json.

Usage:
    uv run python scripts/run_intrinsic.py \
        eval=embedding_representation_geometry \
        embeddings_npz=results/runs/.../embeddings_train.npz \
        model.name=biomedclip

HPC:
    sbatch scripts/slurm/embedding_representation_geometry.sbatch
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from radembedbench.preprocessing import Pipeline, preprocess

log = logging.getLogger(__name__)


def main() -> None:
    """Hydra-managed entry point."""
    _run()


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def _run(cfg: DictConfig) -> None:
    """Compute all intrinsic geometry metrics on pre-extracted embeddings."""
    from radembedbench.evals.add_metrics import (
        class_separation,
        healthy_path_separation,
        hubness_stats,
        isoscore,
        isotropy_mu,
        linear_separability,
        rankme,
    )

    embeddings_npz = Path(cfg.get("embeddings_npz", ""))
    if not embeddings_npz.exists():
        raise FileNotFoundError(
            f"Embeddings .npz not found: {embeddings_npz}. "
            "Run scripts/embed.py first."
        )

    log.info("Loading embeddings from %s", embeddings_npz)
    data = np.load(embeddings_npz, allow_pickle=True)
    Z = data["embeddings"].astype(np.float32)
    labels = data.get("labels", None)

    remove_top_pcs = int(cfg.eval.get("remove_top_pcs", 0))
    log.info("Applying GEOMETRY preprocessing (remove_top_pcs=%d)", remove_top_pcs)
    Z_geo = preprocess(Z, Pipeline.GEOMETRY, remove_top_pcs=remove_top_pcs)

    log.info("Computing intrinsic metrics on %d×%d matrix", *Z_geo.shape)

    results: dict = {
        "model": cfg.model.name,
        "n_samples": int(Z_geo.shape[0]),
        "embedding_dim": int(Z_geo.shape[1]),
        "preprocessing": "geometry",
        "remove_top_pcs": remove_top_pcs,
    }

    configured_metrics = cfg.eval.get("metrics", [
        "rankme", "isoscore", "isotropy_mu", "hubness_stats",
        "linear_separability", "class_separation",
    ])

    if "rankme" in configured_metrics:
        result = rankme(Z_geo)
        results["rankme"] = {"value": result.value, "extras": result.extras}
        log.info("RankMe = %.2f", result.value)

    if "isoscore" in configured_metrics:
        result = isoscore(Z_geo)
        results["isoscore"] = {"value": result.value}
        log.info("IsoScore = %.4f", result.value)

    if "isotropy_mu" in configured_metrics:
        # isotropy_mu requires L2-normalized input.
        Z_l2 = Z_geo / (np.linalg.norm(Z_geo, axis=1, keepdims=True) + 1e-12)
        result = isotropy_mu(Z_l2)
        results["isotropy_mu"] = {"value": result.value}
        log.info("isotropy_mu = %.4f", result.value)

    k_hub = int(cfg.eval.get("hubness_k", 10))
    if "hubness_stats" in configured_metrics:
        # Hubness uses L2-normalized embeddings for cosine kNN.
        Z_l2 = Z_geo / (np.linalg.norm(Z_geo, axis=1, keepdims=True) + 1e-12)
        result = hubness_stats(Z_l2, k=k_hub)
        results["hubness"] = {"value": result.value, "extras": result.extras}
        log.info("Hubness skewness = %.4f", result.value)

    # Canonical .npz schema stores labels as (N, n_label_names) — one-hot for
    # single-label datasets, multi-hot for multi-label ones. The label-based
    # geometry metrics below assume a single dominant class per sample, so a
    # multi-hot row is collapsed via argmax (dominant label). Older exports
    # may still carry a flat (N,) integer array — both are supported.
    if labels is not None:
        labels = np.asarray(labels)
        y = labels.argmax(axis=1).astype(np.int64) if labels.ndim == 2 else labels.astype(np.int64)

        if "linear_separability" in configured_metrics:
            n_folds = int(cfg.eval.get("linear_sep_n_folds", 5))
            result = linear_separability(Z_geo, y, n_folds=n_folds)
            results["linear_separability"] = {"value": result.value, "extras": result.extras}
            log.info("Linear separability AUC = %.4f", result.value)

        if "class_separation" in configured_metrics:
            result = class_separation(Z_geo, y)
            results["class_separation"] = {"value": result.value, "extras": result.extras}
            log.info("Silhouette = %.4f, DB = %.4f",
                     result.extras["silhouette"], result.extras["davies_bouldin"])

        if "healthy_path_separation" in configured_metrics:
            # Expects binary labels where 0 = healthy / no finding, 1 = any pathology.
            y_binary = (y > 0).astype(np.int64)
            Z_l2 = Z_geo / (np.linalg.norm(Z_geo, axis=1, keepdims=True) + 1e-12)
            result = healthy_path_separation(Z_l2, y_binary)
            results["healthy_path_separation"] = {"value": result.value, "extras": result.extras}
            log.info("Healthy/Path separation margin = %.4f", result.value)
    else:
        log.warning("No labels found in .npz — skipping label-dependent metrics.")

    # --- Write output ---
    output_dir = Path(
        cfg.eval.get("output_dir", f"results/embedding_representation_geometry/{cfg.model.name}")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    log.info("Embedding Representation Geometry metrics written to %s", metrics_path)


if __name__ == "__main__":
    main()
