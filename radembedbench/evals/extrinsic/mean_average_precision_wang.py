"""Mean average precision for MedFMC multi-label classification (Wang et al. 2023).

Reference: Wang et al. 2023, Table 2 — mAP and AUC_multilabel metrics.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def mean_average_precision(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float]:
    """Compute macro mean average precision (mAP) for multi-label classification.

    Following MedFMC: mAP is computed per-class and then averaged (macro).
    Classes with no positive samples are excluded from the average.

    Args:
        y_true: (N, n_classes) float32 binary label matrix.
        y_score: (N, n_classes) float32 predicted score matrix.

    Returns:
        Dict with key 'map' containing the macro mAP value.
    """
    y_true = np.asarray(y_true, dtype=np.float32)
    y_score = np.asarray(y_score, dtype=np.float32)
    n_classes = y_true.shape[1]

    ap_per_class: list[float] = []
    for cls in range(n_classes):
        if y_true[:, cls].sum() == 0:
            # Skip classes with no positive samples (undefined AP).
            continue
        ap = float(average_precision_score(y_true[:, cls], y_score[:, cls]))
        ap_per_class.append(ap)

    macro_map = float(np.mean(ap_per_class)) if ap_per_class else 0.0
    return {"map": macro_map}
