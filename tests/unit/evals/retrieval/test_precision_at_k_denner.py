"""Unit tests for radembedbench.evals.retrieval.precision_at_k_denner.

Synthetic in-memory numpy arrays — no real data, no model weights, no
filesystem access.
"""

from __future__ import annotations

import numpy as np
import pytest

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


class TestPrecisionAtK:
    def test_perfect_retrieval_p1(self) -> None:
        """When all top-1 neighbours share the query class, micro P@1 must be 1.0."""
        from radembedbench.evals.retrieval.precision_at_k_denner import precision_at_k

        query_labels = np.array([0, 1, 2])
        retrieved_labels = np.array([[0, 0], [1, 1], [2, 2]])
        result = precision_at_k(retrieved_labels, query_labels, k=1)
        assert result["micro"] == pytest.approx(1.0)

    def test_zero_retrieval_p1(self) -> None:
        """When no top-1 neighbours share the query class, micro P@1 must be 0.0."""
        from radembedbench.evals.retrieval.precision_at_k_denner import precision_at_k

        query_labels = np.array([0, 1, 2])
        retrieved_labels = np.array([[1, 2], [0, 2], [0, 1]])
        result = precision_at_k(retrieved_labels, query_labels, k=1)
        assert result["micro"] == pytest.approx(0.0)

    def test_partial_retrieval(self) -> None:
        """2 out of 4 top neighbours match → P@4 == 0.5."""
        from radembedbench.evals.retrieval.precision_at_k_denner import precision_at_k

        query_labels = np.array([0])
        retrieved_labels = np.array([[0, 1, 0, 1]])
        result = precision_at_k(retrieved_labels, query_labels, k=4)
        assert result["micro"] == pytest.approx(0.5)

    def test_micro_vs_macro_differ_for_imbalanced(self) -> None:
        """Micro and macro P@1 must differ when class frequencies in retrieved set are unequal."""
        from radembedbench.evals.retrieval.precision_at_k_denner import precision_at_k

        # Class 0 has 10 queries (all correct), class 1 has 1 query (wrong).
        query_labels = np.array([0] * 10 + [1])
        retrieved_labels = np.array([[0]] * 10 + [[0]])
        result = precision_at_k(retrieved_labels, query_labels, k=1)
        # Micro = 10/11; Macro = mean(class-0=1.0, class-1=0.0) = 0.5.
        assert result["micro"] != pytest.approx(result["macro"], abs=0.05)

    def test_output_contains_micro_and_macro_keys(self) -> None:
        from radembedbench.evals.retrieval.precision_at_k_denner import precision_at_k

        _g, _gl, _q, ql = _make_gallery_query(n_classes=3)
        retrieved = np.zeros((len(ql), 5), dtype=np.int64)
        result = precision_at_k(retrieved, ql, k=5)
        assert "micro" in result
        assert "macro" in result

    def test_p_at_k_for_multiple_k(self) -> None:
        """precision_at_k must accept k=1,3,5,10 without error."""
        from radembedbench.evals.retrieval.precision_at_k_denner import precision_at_k

        _g, _gl, _q, ql = _make_gallery_query()
        retrieved = np.zeros((len(ql), 10), dtype=np.int64)
        for k in [1, 3, 5, 10]:
            result = precision_at_k(retrieved, ql, k=k)
            assert "micro" in result
