"""Extrinsic downstream KPIs: linear / MLP / kNN / LoRA-adapter probes.

Phase 2 adds the actual probe implementations and shot-curve sweeps.
"""

from radembedbench.evals.extrinsic.base import BaseProbe, ProbeResult

__all__ = ["BaseProbe", "ProbeResult"]
