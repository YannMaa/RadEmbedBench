"""Extrinsic downstream-probe / few-shot KPIs for CBMIR and MedFMC.

    linear_probe_denner            — single-split logistic regression probe (CBMIR)
    knn_probe_denner                — cosine kNN classifier probe (CBMIR)
    meta_baseline_wang               — patient-wise few-shot sampling + cosine-centroid
                                        classification protocol (MedFMC)
    mean_average_precision_wang    — macro mAP for multi-label predictions (MedFMC)
    per_class_auc_wang              — per-class ROC-AUC for multi-label predictions (MedFMC)

Phase 2 may add MLP / LoRA-adapter probes under the shared ``BaseProbe`` scaffold below.
"""

from radembedbench.evals.extrinsic.base import BaseProbe, ProbeResult
from radembedbench.evals.extrinsic.knn_probe_denner import knn_classify
from radembedbench.evals.extrinsic.linear_probe_denner import linear_probe_eval
from radembedbench.evals.extrinsic.mean_average_precision_wang import mean_average_precision
from radembedbench.evals.extrinsic.meta_baseline_wang import (
    compute_class_centroids,
    cosine_predict,
    run_shot_curve,
    sample_support_set,
)
from radembedbench.evals.extrinsic.per_class_auc_wang import per_class_auc

__all__ = [
    "BaseProbe",
    "ProbeResult",
    "compute_class_centroids",
    "cosine_predict",
    "knn_classify",
    "linear_probe_eval",
    "mean_average_precision",
    "per_class_auc",
    "run_shot_curve",
    "sample_support_set",
]
