"""Class separation — Davies-Bouldin index + cosine silhouette score.

Reference:
    Davies & Bouldin 1979 — A Cluster Separation Measure.
    Rousseeuw 1987 — Silhouettes: a graphical aid to the interpretation and
    validation of cluster analysis.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import LabelEncoder

from radembedbench.evals.add_metrics.base import MetricResult


def class_separation(
    Z: np.ndarray,
    y: np.ndarray,
    *,
    max_samples_silhouette: int = 5000,
    seed: int = 0,
) -> MetricResult:
    """Compute Davies-Bouldin index and cosine silhouette score.

    Args:
        Z: Centered embedding matrix (N, D), float32.
        y: Integer class labels (N,).
        max_samples_silhouette: Subsample for silhouette if N is large
            (silhouette is O(N²)).
        seed: RNG seed for subsampling.

    Returns:
        MetricResult with name='class_separation'.
        Value = silhouette score (higher = better).
        Extras: 'davies_bouldin' (lower = better), 'silhouette'.
    """
    Z = np.asarray(Z, dtype=np.float32)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Davies-Bouldin index (uses Euclidean distance internally).
    db_score = float(davies_bouldin_score(Z, y_enc))

    # Silhouette with cosine metric. Subsample if needed to bound O(N²) cost.
    rng = np.random.default_rng(seed)
    if Z.shape[0] > max_samples_silhouette:
        idx = rng.choice(Z.shape[0], size=max_samples_silhouette, replace=False)
        Z_sub, y_sub = Z[idx], y_enc[idx]
    else:
        Z_sub, y_sub = Z, y_enc

    sil_score = float(silhouette_score(Z_sub, y_sub, metric="cosine"))

    return MetricResult(
        name="class_separation",
        value=sil_score,
        extras={"davies_bouldin": db_score, "silhouette": sil_score},
    )
