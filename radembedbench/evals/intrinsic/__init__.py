"""Intrinsic embedding KPIs (label-based and label-free).

Phase 2 adds: linear-probe accuracy, kNN, silhouette, Davies-Bouldin,
Calinski-Harabasz, Fisher-discriminant, CKA, IsoScore, RankMe, effective
rank, TwoNN intrinsic dim, alignment & uniformity, hubness, IRS, Vendi.
"""

from radembedbench.evals.intrinsic.base import IntrinsicMetric, MetricResult

__all__ = ["IntrinsicMetric", "MetricResult"]
