"""Unit tests for radembedbench.benchmarks.cbmir.evaluate.

All tests use synthetic in-memory numpy arrays — no real data, no model weights,
no filesystem access. Tests are written before implementation (TDD) and define
the exact contract that evaluate.py must satisfy.
"""

from __future__ import annotations

import numpy as np
import pytest

RNG = np.random.default_rng(0)

# ---------------------------------------------------------------------------
# Synthetic data builders
# ---------------------------------------------------------------------------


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

    # Create cluster centres far apart so cosine retrieval is near-perfect.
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
    # L2-normalise as required by cosine FAISS index.
    gallery_emb_arr /= np.linalg.norm(gallery_emb_arr, axis=1, keepdims=True)
    query_emb_arr /= np.linalg.norm(query_emb_arr, axis=1, keepdims=True)

    return (
        gallery_emb_arr,
        np.array(gallery_labels, dtype=np.int64),
        query_emb_arr,
        np.array(query_labels, dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# T2.1: precision_at_k
# ---------------------------------------------------------------------------


class TestPrecisionAtK:
    def test_perfect_retrieval_p1(self) -> None:
        """When all top-1 neighbours share the query class, micro P@1 must be 1.0."""
        from radembedbench.benchmarks.cbmir.evaluate import precision_at_k

        # retrieved_labels[i] = list of top-k labels for query i.
        query_labels = np.array([0, 1, 2])
        retrieved_labels = np.array([[0, 0], [1, 1], [2, 2]])
        result = precision_at_k(retrieved_labels, query_labels, k=1)
        assert result["micro"] == pytest.approx(1.0)

    def test_zero_retrieval_p1(self) -> None:
        """When no top-1 neighbours share the query class, micro P@1 must be 0.0."""
        from radembedbench.benchmarks.cbmir.evaluate import precision_at_k

        query_labels = np.array([0, 1, 2])
        retrieved_labels = np.array([[1, 2], [0, 2], [0, 1]])
        result = precision_at_k(retrieved_labels, query_labels, k=1)
        assert result["micro"] == pytest.approx(0.0)

    def test_partial_retrieval(self) -> None:
        """2 out of 4 top neighbours match → P@4 == 0.5."""
        from radembedbench.benchmarks.cbmir.evaluate import precision_at_k

        query_labels = np.array([0])
        retrieved_labels = np.array([[0, 1, 0, 1]])
        result = precision_at_k(retrieved_labels, query_labels, k=4)
        assert result["micro"] == pytest.approx(0.5)

    def test_micro_vs_macro_differ_for_imbalanced(self) -> None:
        """Micro and macro P@1 must differ when class frequencies in retrieved set are unequal."""
        from radembedbench.benchmarks.cbmir.evaluate import precision_at_k

        # Class 0 has 10 queries (all correct), class 1 has 1 query (wrong).
        query_labels = np.array([0] * 10 + [1])
        retrieved_labels = np.array([[0]] * 10 + [[0]])
        result = precision_at_k(retrieved_labels, query_labels, k=1)
        # Micro = 10/11; Macro = mean(class-0=1.0, class-1=0.0) = 0.5.
        assert result["micro"] != pytest.approx(result["macro"], abs=0.05)

    def test_output_contains_micro_and_macro_keys(self) -> None:
        from radembedbench.benchmarks.cbmir.evaluate import precision_at_k

        _g, _gl, _q, ql = _make_gallery_query(n_classes=3)
        retrieved = np.zeros((len(ql), 5), dtype=np.int64)
        result = precision_at_k(retrieved, ql, k=5)
        assert "micro" in result
        assert "macro" in result

    def test_p_at_k_for_multiple_k(self) -> None:
        """precision_at_k must accept k=1,3,5,10 without error."""
        from radembedbench.benchmarks.cbmir.evaluate import precision_at_k

        _g, _gl, _q, ql = _make_gallery_query()
        retrieved = np.zeros((len(ql), 10), dtype=np.int64)
        for k in [1, 3, 5, 10]:
            result = precision_at_k(retrieved, ql, k=k)
            assert "micro" in result


# ---------------------------------------------------------------------------
# T2.2: kNN classification
# ---------------------------------------------------------------------------


class TestKnnClassify:
    def test_high_accuracy_on_separated_clusters(self) -> None:
        """kNN must achieve > 0.9 F1 on well-separated synthetic clusters."""
        from radembedbench.benchmarks.cbmir.evaluate import knn_classify

        g_emb, g_labels, q_emb, q_labels = _make_gallery_query(
            n_classes=4, gallery_per_class=50, query_per_class=20, separation=15.0
        )
        result = knn_classify(g_emb, g_labels, q_emb, q_labels, k=5)
        assert result["f1_macro"] > 0.9

    def test_output_keys_present(self) -> None:
        from radembedbench.benchmarks.cbmir.evaluate import knn_classify

        g_emb, g_labels, q_emb, q_labels = _make_gallery_query()
        result = knn_classify(g_emb, g_labels, q_emb, q_labels, k=3)
        assert "f1_macro" in result
        assert "aurpc" in result


# ---------------------------------------------------------------------------
# T2.3: Linear probe evaluation
# ---------------------------------------------------------------------------


class TestLinearProbeEval:
    def test_high_aurpc_on_separable_data(self) -> None:
        """Logistic regression probe must achieve AURPC > 0.9 on linearly separable data."""
        from radembedbench.benchmarks.cbmir.evaluate import linear_probe_eval

        rng = np.random.default_rng(1)
        n, d, _n_classes = 400, 32, 4
        X_train = rng.standard_normal((n, d)).astype(np.float32)
        X_test = rng.standard_normal((n // 4, d)).astype(np.float32)
        # Labels determined by dominant dimension — linearly separable.
        y_train = (np.argmax(X_train.reshape(n, 4, d // 4).mean(axis=2), axis=1)).astype(np.int64)
        y_test = (np.argmax(X_test.reshape(n // 4, 4, d // 4).mean(axis=2), axis=1)).astype(np.int64)
        result = linear_probe_eval(X_train, y_train, X_test, y_test)
        assert result["aurpc"] > 0.9

    def test_output_keys_present(self) -> None:
        from radembedbench.benchmarks.cbmir.evaluate import linear_probe_eval

        g_emb, g_labels, q_emb, q_labels = _make_gallery_query(
            gallery_per_class=40, query_per_class=10
        )
        result = linear_probe_eval(g_emb, g_labels, q_emb, q_labels)
        assert "aurpc" in result
        assert "f1_macro" in result


# ---------------------------------------------------------------------------
# T2.4: Index-size ablation
# ---------------------------------------------------------------------------


class TestIndexSizeAblation:
    def test_larger_gallery_improves_precision(self) -> None:
        """P@1 must be at least as good (or better) for larger gallery on clean clusters."""
        from radembedbench.benchmarks.cbmir.evaluate import index_size_ablation

        g_emb, g_labels, q_emb, q_labels = _make_gallery_query(
            n_classes=3, gallery_per_class=200, query_per_class=20, separation=15.0
        )
        results = index_size_ablation(g_emb, g_labels, q_emb, q_labels, sizes=[5, 20, 100])
        p1_values = [r["micro"] for r in results.values()]
        # P@1 should not decrease monotonically as gallery grows on clean data.
        # We just check the largest gallery has at least as good P@1 as the smallest.
        assert p1_values[-1] >= p1_values[0] - 0.05  # allow small tolerance

    def test_ablation_returns_expected_keys(self) -> None:
        from radembedbench.benchmarks.cbmir.evaluate import index_size_ablation

        g_emb, g_labels, q_emb, q_labels = _make_gallery_query(
            gallery_per_class=50, query_per_class=10
        )
        results = index_size_ablation(g_emb, g_labels, q_emb, q_labels, sizes=[5, 20])
        assert 5 in results
        assert 20 in results
