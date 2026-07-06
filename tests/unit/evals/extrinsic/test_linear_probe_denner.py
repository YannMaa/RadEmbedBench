"""Unit tests for radembedbench.evals.extrinsic.linear_probe_denner.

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


class TestLinearProbeEval:
    def test_high_aurpc_on_separable_data(self) -> None:
        """Logistic regression probe must achieve AURPC > 0.9 on linearly separable data."""
        from radembedbench.evals.extrinsic.linear_probe_denner import linear_probe_eval

        rng = np.random.default_rng(1)
        n, d, _n_classes = 400, 32, 4
        X_train = rng.standard_normal((n, d)).astype(np.float32)
        X_test = rng.standard_normal((n // 4, d)).astype(np.float32)
        # Labels determined by dominant dimension — linearly separable.
        y_train = (np.argmax(X_train.reshape(n, 4, d // 4).mean(axis=2), axis=1)).astype(np.int64)
        y_test = (np.argmax(X_test.reshape(n // 4, 4, d // 4).mean(axis=2), axis=1)).astype(
            np.int64
        )
        result = linear_probe_eval(X_train, y_train, X_test, y_test)
        assert result["aurpc"] > 0.9

    def test_output_keys_present(self) -> None:
        from radembedbench.evals.extrinsic.linear_probe_denner import linear_probe_eval

        g_emb, g_labels, q_emb, q_labels = _make_gallery_query(
            gallery_per_class=40, query_per_class=10
        )
        result = linear_probe_eval(g_emb, g_labels, q_emb, q_labels)
        assert "aurpc" in result
        assert "f1_macro" in result
