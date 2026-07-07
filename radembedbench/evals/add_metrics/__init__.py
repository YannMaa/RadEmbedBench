"""Exploratory / thesis-specific embedding diagnostics — not official MedFMC/CBMIR.

These metrics support the optional Embedding Representation Geometry track
(formerly "Stream 1"). They are **not** part of the official MedFMC or CBMIR
benchmark reproduction protocols.

Each metric lives in its own ``<metric_name>_<source>.py`` module:

    rankme_garrido                        — effective rank (Garrido et al. 2023)
    isoscore_rudman                       — isotropy via covariance spectrum (Rudman et al. 2022)
    isotropy_mu_viswanath                 — isotropy via random projections (Mu & Viswanath 2018)
    hubness_radovanovic                   — N_k skewness (Radovanović et al. 2010)
    linear_separability_tian              — stratified logistic probe macro AUC (Tian et al. 2020)
    class_separation_davies_silhouette    — Davies-Bouldin + silhouette
    healthy_path_separation_thesis        — binary cluster separation margin (this thesis)

All functions operate on centered, float32 numpy arrays (output of
``radembedbench.preprocessing.preprocess(Z, Pipeline.GEOMETRY, ...)``).
Apply preprocessing BEFORE calling these functions.

For the official MedFMC linear-separability metric (frozen backbone + linear FC;
Acc/AUC/mAP), see ``radembedbench.evals.intrinsic.linear_separability_wang``.
"""

from radembedbench.evals.add_metrics.base import IntrinsicMetric, MetricResult
from radembedbench.evals.add_metrics.class_separation_davies_silhouette import class_separation
from radembedbench.evals.add_metrics.healthy_path_separation_thesis import healthy_path_separation
from radembedbench.evals.add_metrics.hubness_radovanovic import hubness_stats
from radembedbench.evals.add_metrics.isoscore_rudman import isoscore
from radembedbench.evals.add_metrics.isotropy_mu_viswanath import isotropy_mu
from radembedbench.evals.add_metrics.linear_separability_tian import linear_separability
from radembedbench.evals.add_metrics.rankme_garrido import rankme

__all__ = [
    "IntrinsicMetric",
    "MetricResult",
    "class_separation",
    "healthy_path_separation",
    "hubness_stats",
    "isoscore",
    "isotropy_mu",
    "linear_separability",
    "rankme",
]
