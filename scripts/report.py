"""Retrieval-augmented reporting entry point (Phase 3 Option B). Phase 0 stub."""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._common import bootstrap


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    ctx, logger = bootstrap(cfg, run_kind="report")
    try:
        logger.warning(
            "scripts/report.py is a Phase-0 stub. Phase 3 Option B adds CheXbert-F1 / RadGraph-F1 / GREEN-Score."
        )
        ctx.log_metrics({"report/stub_ok": 1.0})
        ctx.log_summary({"phase0_stub": True, "todo": "implement in phase 3 option B"})
    finally:
        ctx.finish()


if __name__ == "__main__":
    main()
