"""Retrieval evaluation entry point (Phase 2). Phase 0 stub."""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._common import bootstrap


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    ctx, logger = bootstrap(cfg, run_kind="retrieve")
    try:
        logger.warning("scripts/retrieve.py is a Phase-0 stub. Phase 2 adds Recall@k / nDCG / IRS.")
        ctx.log_metrics({"retrieve/stub_ok": 1.0})
        ctx.log_summary({"phase0_stub": True, "todo": "implement in phase 2"})
    finally:
        ctx.finish()


if __name__ == "__main__":
    main()
