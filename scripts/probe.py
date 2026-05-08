"""Frozen-feature probe entry point (Phase 2). Phase 0 stub: validates
plumbing only and emits a placeholder metric so the pipeline runs end-to-end.
"""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._common import bootstrap


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    ctx, logger = bootstrap(cfg, run_kind="probe")
    try:
        logger.warning(
            "scripts/probe.py is a Phase-0 stub. Phase 2 will fit linear / MLP / kNN / LoRA probes."
        )
        ctx.log_metrics({"probe/stub_ok": 1.0})
        ctx.log_summary({"phase0_stub": True, "todo": "implement in phase 2"})
    finally:
        ctx.finish()


if __name__ == "__main__":
    main()
