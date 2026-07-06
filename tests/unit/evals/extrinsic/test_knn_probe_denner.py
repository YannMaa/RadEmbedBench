"""Unit tests for radembedbench.evals.extrinsic.knn_probe_denner.

Synthetic in-memory numpy arrays — no real data, no model weights, no
filesystem access.
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(0)


def _make_gallery_query(
    n_classes: int = 5,
    gallery_per_class: int = 20,
    query_per_class: int = 4,
    dim: int = 32,
    separation: float = 10.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (gallery_emb, gallery_labels, query_emb, query_labels).

    Well-separated Gaussian clusters are used so retrieval tests can assert
    high precision when separation is large.
    """
    if rng is None:
        rng = RNG

    centres = rng.standard_normal((n_classes, dim)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    centres *= separation

    gallery_emb, gallery_labels = [], []
    query_emb, query_labels = [], []

    for cls_id, centre in enumerate(centres):
        g_noise = rng.standard_normal((gallery_per_class, dim)).astype(np.float32)
        gallery_emb.append(centre + g_noise * 0.1)
        gallery_labels.extend([cls_id] * gallery_per_class)

        q_noise = rng.standard_normal((query_per_class, dim)).astype(np.float32)
        query_emb.append(centre + q_noise * 0.1)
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


class TestKnnClassify:
    def test_high_accuracy_on_separated_clusters(self) -> None:
        """kNN must achieve > 0.9 F1 on well-separated synthetic clusters."""
        from radembedbench.evals.extrinsic.knn_probe_denner import knn_classify

        g_emb, g_labels, q_emb, q_labels = _make_gallery_query(
            n_classes=4, gallery_per_class=50, query_per_class=20, separation=15.0
        )
        result = knn_classify(g_emb, g_labels, q_emb, q_labels, k=5)
        assert result["f1_macro"] > 0.9

    def test_output_keys_present(self) -> None:
        from radembedbench.evals.extrinsic.knn_probe_denner import knn_classify

        g_emb, g_labels, q_emb, q_labels = _make_gallery_query()
        result = knn_classify(g_emb, g_labels, q_emb, q_labels, k=3)
        assert "f1_macro" in result
        assert "aurpc" in result
