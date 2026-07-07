"""Official MedFMC intrinsic-geometry metrics (Wang et al. 2023).

This package holds benchmark metrics that belong to the MedFMC **Intrinsic
Geometry / Linear separability** cell: frozen backbone + linear FC probe
(Transfer Learning Baseline, Table 4).

Exploratory / thesis-specific geometry diagnostics (RankMe, IsoScore, hubness,
Tian-style linear separability, etc.) live in
``radembedbench.evals.add_metrics`` — not here.
"""

from radembedbench.evals.intrinsic.linear_separability_wang import (
    run_linear_probe_full_pool,
    run_linear_probe_shot_curve,
)

__all__ = [
    "run_linear_probe_full_pool",
    "run_linear_probe_shot_curve",
]
