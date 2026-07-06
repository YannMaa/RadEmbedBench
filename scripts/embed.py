"""Embedding-extraction entry point.

Works uniformly for any ``radembedbench.data.base.BaseDataset`` implementation
(``DummyImageDataset``, ``CheXpertCBMIR``, ``MedFMCChestDataset``, ...) since
every dataset yields ``DatasetSample`` objects with the image, per-label
values, and (optional) patient id already attached — no dataset-specific
branching lives here.

Usage::

    python scripts/embed.py +experiment=smoke
    python scripts/embed.py model=dummy data=dummy seed=0
    python scripts/embed.py model=biomedclip data=chexpert data.split=train seed=42
"""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig

# Make ``import radembedbench`` work when running ``python scripts/embed.py``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radembedbench.embeddings import EmbeddingArtifact
from scripts._common import bootstrap


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    ctx, logger = bootstrap(cfg, run_kind="embed")
    try:
        dataset = instantiate(cfg.data)
        embedder = instantiate(cfg.model)
        logger.info(
            "Embedding %d samples from %s with %s (D=%d)",
            len(dataset),
            dataset.name,
            embedder.info.name,
            embedder.info.embedding_dim,
        )

        # Works uniformly for any BaseDataset (DummyImageDataset, CheXpertCBMIR,
        # MedFMCChestDataset, ...) — each DatasetSample carries its own image,
        # per-label values (aligned to dataset.label_names), and patient id.
        label_names = list(dataset.label_names)
        sample_ids: list[str] = []
        images: list[np.ndarray] = []
        label_rows: list[list[float]] = []
        patient_ids: list[str] = []
        for sample in dataset:
            sample_ids.append(sample.sample_id)
            img = sample.extra.get("image")
            if img is None:
                raise RuntimeError(
                    f"Dataset sample missing extra['image']: {sample.sample_id}"
                )
            images.append(np.asarray(img))
            label_rows.append([float(sample.labels.get(name, 0.0)) for name in label_names])
            patient_ids.append(sample.subgroup.get("patient_id", sample.sample_id))

        embeddings = embedder.encode_images(images)
        if bool(cfg.eval.get("l2_normalize", True)):
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
            embeddings = embeddings / norms

        # (N, len(label_names)) float32 — one-hot for single-label datasets,
        # multi-hot for multi-label datasets. Empty when the dataset has no labels.
        labels_matrix = (
            np.asarray(label_rows, dtype=np.float32)
            if label_names
            else None
        )

        artifact = EmbeddingArtifact(
            embeddings=embeddings.astype(np.float32),
            sample_ids=sample_ids,
            model_info={
                "name": embedder.info.name,
                "revision": embedder.info.revision,
                "embedding_dim": embedder.info.embedding_dim,
                "pooling": embedder.info.pooling,
                "license": embedder.info.license,
            },
            dataset_name=dataset.name,
            split=dataset.split,
            pooling=embedder.info.pooling,
            l2_normalized=bool(cfg.eval.get("l2_normalize", True)),
            labels=labels_matrix,
            patient_ids=patient_ids or None,
            label_names=label_names or None,
        )

        out_path = ctx.output_dir / f"embeddings_{dataset.name}_{dataset.split}.npz"
        artifact.save(out_path)
        logger.info("Wrote %s (shape=%s)", out_path, embeddings.shape)

        ctx.log_metrics(
            {
                "embed/n_samples": float(embeddings.shape[0]),
                "embed/dim": float(embeddings.shape[1]),
                "embed/mean_norm": float(np.linalg.norm(embeddings, axis=1).mean()),
            }
        )
        ctx.log_summary(
            {
                "manifest_hash": dataset.manifest_hash(),
                "embedding_path": str(out_path),
            }
        )
    finally:
        ctx.finish()


if __name__ == "__main__":
    main()
