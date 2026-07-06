"""Unit tests for radembedbench.benchmarks.cbmir.run.run_cbmir_pipeline.

Tests the orchestrator directly with in-memory numpy arrays (no .npz I/O,
no Hydra) — the full-artifact round trip is covered by the root-level
``tests/test_cbmir_pipeline.py`` integration test.
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(0)


def _make_gallery_query(
    n_classes: int = 4,
    gallery_per_class: int = 30,
    query_per_class: int = 8,
    dim: int = 16,
    separation: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centres = RNG.standard_normal((n_classes, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    centres *= separation

    gallery_emb, gallery_labels = [], []
    query_emb, query_labels = [], []
    for cls_id, centre in enumerate(centres):
        gallery_emb.append(centre + RNG.standard_normal((gallery_per_class, dim)).astype(np.float32) * 0.1)
        gallery_labels.extend([cls_id] * gallery_per_class)
        query_emb.append(centre + RNG.standard_normal((query_per_class, dim)).astype(np.float32) * 0.1)
        query_labels.extend([cls_id] * query_per_class)

    gallery_emb_arr = np.vstack(gallery_emb).astype(np.float32)
    query_emb_arr = np.vstack(query_emb).astype(np.float32)
    gallery_emb_arr /= np.linalg.norm(gallery_emb_arr, axis=1, keepdims=True)
    query_emb_arr /= np.linalg.norm(query_emb_arr, axis=1, keepdims=True)

    return (
        gallery_emb_arr,
        np.array(gallery_labels, dtype=np.int64),
        query_emb_arr,
        np.array(query_labels, dtype=np.int64),
    )


def test_run_cbmir_pipeline_returns_expected_keys() -> None:
    from radembedbench.benchmarks.cbmir.run import run_cbmir_pipeline

    g_emb, g_labels, q_emb, q_labels = _make_gallery_query()
    results = run_cbmir_pipeline(
        g_emb, g_labels, q_emb, q_labels, k_values=[1, 3], knn_k=5, ablation_sizes=[5, 10]
    )

    assert set(results.keys()) >= {
        "n_gallery", "n_query", "embedding_dim",
        "precision_at_k", "knn", "linear_probe", "ablation",
    }
    assert results["n_gallery"] == len(g_emb)
    assert results["n_query"] == len(q_emb)
    assert set(results["precision_at_k"].keys()) == {"p_at_1", "p_at_3"}
    assert set(results["ablation"].keys()) == {"5", "10"}


def test_run_cbmir_pipeline_defaults_apply_without_explicit_kwargs() -> None:
    from radembedbench.benchmarks.cbmir.run import run_cbmir_pipeline

    g_emb, g_labels, q_emb, q_labels = _make_gallery_query(gallery_per_class=15, query_per_class=5)
    results = run_cbmir_pipeline(g_emb, g_labels, q_emb, q_labels)
    assert "p_at_1" in results["precision_at_k"]
    assert "p_at_10" in results["precision_at_k"]
