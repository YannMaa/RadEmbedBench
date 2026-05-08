"""Shared bootstrap for all Hydra entry points.

Every CLI:
    1. seeds RNGs deterministically,
    2. sets up logging,
    3. captures hardware + git SHA via :class:`RunContext`,
    4. starts a (possibly disabled) W&B / codecarbon run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from radembedbench.utils import RunContext, get_logger, init_run, seed_everything, setup_logging


def bootstrap(cfg: DictConfig, *, run_kind: str) -> tuple[RunContext, Any]:
    """Initialise tracking + return ``(ctx, logger)``.

    The caller is responsible for ``ctx.finish()`` (or use the context-manager
    wrapper :func:`radembedbench.utils.tracking.run_context`).
    """
    setup_logging("INFO")
    logger = get_logger(f"radembedbench.{run_kind}")

    seed_everything(int(cfg.seed), deterministic=bool(cfg.get("deterministic", True)))

    output_dir = Path(cfg.paths.outputs_dir) / cfg.run.name
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved = OmegaConf.to_container(cfg, resolve=True)
    config_dump = output_dir / "config.resolved.yaml"
    config_dump.write_text(OmegaConf.to_yaml(cfg, resolve=True))
    logger.info("Resolved Hydra config dumped to %s", config_dump)

    tracking = cfg.get("tracking", {}) or {}
    ctx = init_run(
        name=str(cfg.run.name),
        config=resolved,  # type: ignore[arg-type]
        output_dir=output_dir,
        project=tracking.get("project"),
        entity=tracking.get("entity"),
        tags=[*list(cfg.run.get("tags", []) or []), run_kind],
        enable_wandb=bool(tracking.get("enabled", False)),
        enable_codecarbon=bool(tracking.get("codecarbon", False)),
    )
    logger.info(
        "Run %s | git_sha=%s | dirty=%s | gpus=%s",
        ctx.name,
        ctx.git_sha,
        ctx.git_dirty,
        ctx.hardware.gpu_names,
    )
    return ctx, logger
