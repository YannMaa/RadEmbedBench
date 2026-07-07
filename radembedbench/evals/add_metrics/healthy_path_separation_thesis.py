"""Healthy vs. pathological separation margin — this thesis.

Custom diagnostic (not from prior literature) that measures whether the
"No Finding" / healthy embedding cluster is separated from the pooled
pathological cluster by more than either cluster's internal spread —
a coarse, binary-collapsed complement to the per-class
``class_separation_davies_silhouette`` metric.
"""

from __future__ import annotations

import numpy as np

from radembedbench.evals.add_metrics.base import MetricResult


def healthy_path_separation(Z: np.ndarray, y_binary: np.ndarray) -> MetricResult:
    """Compute the separation between healthy and pathological embedding clusters.

    All distances are computed as cosine distances (1 − cosine similarity).
    Assumes Z is L2-normalized before calling (use preprocessing.l2_normalize
    after centering for geometry metrics, or just after centering).

    Args:
        Z: L2-normalized centered embedding matrix (N, D), float32.
        y_binary: Binary label array (N,), where 0 = healthy and 1 = pathological.

    Returns:
        MetricResult with name='healthy_path_separation'.
        Value = separation_margin (positive = separated; target > 0.10).
        Extras: 'inter_centroid_cosine', 'intra_healthy_cosine',
                'intra_pathological_cosine', 'separation_margin'.
    """
    Z = np.asarray(Z, dtype=np.float32)
    y_binary = np.asarray(y_binary, dtype=np.int64)

    mask_h = y_binary == 0
    mask_p = y_binary == 1

    Z_h = Z[mask_h]
    Z_p = Z[mask_p]

    # Compute cluster centroids and normalize them.
    centroid_h = Z_h.mean(axis=0)
    centroid_p = Z_p.mean(axis=0)
    ch_norm = np.linalg.norm(centroid_h)
    cp_norm = np.linalg.norm(centroid_p)
    if ch_norm < 1e-12 or cp_norm < 1e-12:
        return MetricResult(name="healthy_path_separation", value=0.0)

    centroid_h_n = centroid_h / ch_norm
    centroid_p_n = centroid_p / cp_norm

    # Inter-centroid cosine similarity.
    inter_cosine = float(centroid_h_n @ centroid_p_n)

    # Mean pairwise cosine similarity within each cluster (approximated via centroid).
    # Full pairwise is O(N²); centroid-based approximation scales linearly.
    intra_h = float(np.mean(Z_h @ centroid_h_n))
    intra_p = float(np.mean(Z_p @ centroid_p_n))

    # Separation margin = inter-centroid cosine distance − max intra-cluster similarity.
    # Positive margin means cluster centres are farther apart than clusters are wide.
    margin = float((1.0 - inter_cosine) - max(1.0 - intra_h, 1.0 - intra_p))

    return MetricResult(
        name="healthy_path_separation",
        value=margin,
        extras={
            "inter_centroid_cosine": inter_cosine,
            "intra_healthy_cosine": intra_h,
            "intra_pathological_cosine": intra_p,
            "separation_margin": margin,
        },
    )
