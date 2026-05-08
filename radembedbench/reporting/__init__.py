"""Retrieval-augmented reporting proxy (Phase 3 Option B).

Phase 0 only ships the interface. Phase 3 adds template aggregation, LLM
refinement, and clinical-metric scoring (CheXbert-F1, RadGraph-F1, RadCliQ,
GREEN-Score).
"""

from radembedbench.reporting.base import BaseReportingProxy, ReportingResult

__all__ = ["BaseReportingProxy", "ReportingResult"]
