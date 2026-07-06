"""Per-class ROC-AUC for MedFMC multi-label classification (Wang et al. 2023).

Reference: Wang et al. 2023, Table 2 — mAP and AUC_multilabel metrics.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def per_class_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float]:
    """Compute ROC-AUC for each class independently.

    Args:
        y_true: (N, n_classes) float32 binary label matrix.
        y_score: (N, n_classes) float32 predicted scores.

    Returns:
        Dict mapping 'class_{i}' → AUC value. Classes with no positive or
        all-positive samples receive AUC = 0.5 (random baseline).
    """
    y_true = np.asarray(y_true, dtype=np.float32)
    y_score = np.asarray(y_score, dtype=np.float32)
    n_classes = y_true.shape[1]

    result: dict[str, float] = {}
    for cls in range(n_classes):
        positives = int(y_true[:, cls].sum())
        if positives == 0 or positives == len(y_true):
            # ROC-AUC is undefined when only one class is present.
            result[f"class_{cls}"] = 0.5
            continue
        try:
            auc = float(roc_auc_score(y_true[:, cls], y_score[:, cls]))
        except ValueError:
            auc = 0.5
        result[f"class_{cls}"] = auc

    return result
