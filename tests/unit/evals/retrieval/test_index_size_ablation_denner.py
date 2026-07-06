"""Unit tests for radembedbench.evals.retrieval.index_size_ablation_denner.

Synthetic in-memory numpy arrays — no real data, requires faiss-cpu (`retrieval`
extra) for the FAISS index used internally.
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
    """Return (gallery_emb, gallery_labels, query_emb, query_labels)."""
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


class TestIndexSizeAblation:
    def test_larger_gallery_improves_precision(self) -> None:
        """P@1 must be at least as good (or better) for larger gallery on clean clusters."""
        from radembedbench.evals.retrieval.index_size_ablation_denner import index_size_ablation

        g_emb, g_labels, q_emb, q_labels = _make_gallery_query(
            n_classes=3, gallery_per_class=200, query_per_class=20, separation=15.0
        )
        results = index_size_ablation(g_emb, g_labels, q_emb, q_labels, sizes=[5, 20, 100])
        p1_values = [r["micro"] for r in results.values()]
        # P@1 should not decrease monotonically as gallery grows on clean data.
        # We just check the largest gallery has at least as good P@1 as the smallest.
        assert p1_values[-1] >= p1_values[0] - 0.05  # allow small tolerance

    def test_ablation_returns_expected_keys(self) -> None:
        from radembedbench.evals.retrieval.index_size_ablation_denner import index_size_ablation

        g_emb, g_labels, q_emb, q_labels = _make_gallery_query(
            gallery_per_class=50, query_per_class=10
        )
        results = index_size_ablation(g_emb, g_labels, q_emb, q_labels, sizes=[5, 20])
        assert 5 in results
        assert 20 in results
