"""Intrinsic embedding-space geometry metrics — `embedding_representation_geometry`.

Label-free and label-adjacent diagnostics of the raw embedding space itself
(no downstream probe/classifier is being *evaluated*, though some metrics
use a probe internally as a measurement tool). Each metric lives in its own
``<metric_name>_<source>.py`` module, named after the paper/author whose
definition it follows:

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
"""

from radembedbench.evals.intrinsic.base import IntrinsicMetric, MetricResult
from radembedbench.evals.intrinsic.class_separation_davies_silhouette import class_separation
from radembedbench.evals.intrinsic.healthy_path_separation_thesis import healthy_path_separation
from radembedbench.evals.intrinsic.hubness_radovanovic import hubness_stats
from radembedbench.evals.intrinsic.isoscore_rudman import isoscore
from radembedbench.evals.intrinsic.isotropy_mu_viswanath import isotropy_mu
from radembedbench.evals.intrinsic.linear_separability_tian import linear_separability
from radembedbench.evals.intrinsic.rankme_garrido import rankme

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
