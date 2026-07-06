"""Integration test: synthetic embeddings -> run_cbmir_pipeline -> JSON-shaped dict.

Exercises the full path an HPC run takes after ``scripts/embed.py`` writes
gallery/query ``.npz`` artifacts: ``EmbeddingArtifact.save()`` ->
``np.load()`` -> ``radembedbench.benchmarks.cbmir.run.run_cbmir_pipeline``.
No Hydra, no real data, no model weights.
"""

from __future__ import annotations

import numpy as np

from radembedbench.benchmarks.cbmir.run import run_cbmir_pipeline
from radembedbench.embeddings import EmbeddingArtifact
from radembedbench.preprocessing import Pipeline, preprocess


def _make_split(centres: np.ndarray, n_per_class: int, seed: int):
    n_classes, dim = centres.shape
    rng = np.random.default_rng(seed)

    embeddings, labels = [], []
    for cls_id, centre in enumerate(centres):
        noise = rng.standard_normal((n_per_class, dim)).astype(np.float32) * 0.1
        embeddings.append(centre + noise)
        labels.extend([cls_id] * n_per_class)

    labels_int = np.array(labels, dtype=np.int64)
    labels_onehot = np.zeros((len(labels_int), n_classes), dtype=np.float32)
    labels_onehot[np.arange(len(labels_int)), labels_int] = 1.0

    return np.vstack(embeddings).astype(np.float32), labels_onehot


def test_cbmir_pipeline_end_to_end(tmp_path) -> None:  # type: ignore[no-untyped-def]
    n_classes, dim = 4, 32
    label_names = [f"class_{i}" for i in range(n_classes)]

    # Shared cluster centres so gallery and query classes actually correspond.
    centre_rng = np.random.default_rng(99)
    centres = centre_rng.standard_normal((n_classes, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    centres *= 12.0

    gallery_emb, gallery_labels_onehot = _make_split(centres, n_per_class=40, seed=0)
    query_emb, query_labels_onehot = _make_split(centres, n_per_class=10, seed=1)

    gallery_art = EmbeddingArtifact(
        embeddings=gallery_emb,
        sample_ids=[f"gallery-{i}" for i in range(len(gallery_emb))],
        model_info={"name": "dummy"},
        dataset_name="chexpert",
        split="train",
        pooling="cls",
        l2_normalized=False,
        labels=gallery_labels_onehot,
        label_names=label_names,
    )
    query_art = EmbeddingArtifact(
        embeddings=query_emb,
        sample_ids=[f"query-{i}" for i in range(len(query_emb))],
        model_info={"name": "dummy"},
        dataset_name="chexpert",
        split="test",
        pooling="cls",
        l2_normalized=False,
        labels=query_labels_onehot,
        label_names=label_names,
    )

    gallery_path = tmp_path / "embeddings_chexpert_train.npz"
    query_path = tmp_path / "embeddings_chexpert_test.npz"
    gallery_art.save(gallery_path)
    query_art.save(query_path)

    # Mirrors scripts/run_cbmir.py: load .npz -> project labels -> preprocess -> pipeline.
    gallery_data = np.load(gallery_path, allow_pickle=True)
    query_data = np.load(query_path, allow_pickle=True)

    gallery_labels = gallery_data["labels"].argmax(axis=1).astype(np.int64)
    query_labels = query_data["labels"].argmax(axis=1).astype(np.int64)

    gallery_emb_loaded = preprocess(gallery_data["embeddings"], Pipeline.RETRIEVAL)
    query_emb_loaded = preprocess(query_data["embeddings"], Pipeline.RETRIEVAL)

    results = run_cbmir_pipeline(
        gallery_emb_loaded,
        gallery_labels,
        query_emb_loaded,
        query_labels,
        k_values=[1, 3, 5],
        knn_k=5,
        ablation_sizes=[5, 20],
    )

    # --- Structural assertions (JSON-serialisable shape) ---
    assert results["n_gallery"] == len(gallery_emb)
    assert results["n_query"] == len(query_emb)
    assert results["embedding_dim"] == dim

    assert set(results["precision_at_k"].keys()) == {"p_at_1", "p_at_3", "p_at_5"}
    for p_at_k in results["precision_at_k"].values():
        assert 0.0 <= p_at_k["micro"] <= 1.0
        assert 0.0 <= p_at_k["macro"] <= 1.0

    assert 0.0 <= results["knn"]["f1_macro"] <= 1.0
    assert 0.0 <= results["knn"]["aurpc"] <= 1.0

    assert 0.0 <= results["linear_probe"]["f1_macro"] <= 1.0
    assert 0.0 <= results["linear_probe"]["aurpc"] <= 1.0

    assert set(results["ablation"].keys()) == {"5", "20"}
    for ablation_result in results["ablation"].values():
        assert 0.0 <= ablation_result["micro"] <= 1.0

    # Well-separated synthetic clusters -> retrieval should be near-perfect.
    assert results["precision_at_k"]["p_at_1"]["micro"] > 0.9
