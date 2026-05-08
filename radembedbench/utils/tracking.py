"""Run-context wrapper around Weights & Biases (optional) + codecarbon (optional).

Design goals:

- Never crash a run because W&B / codecarbon is not installed or offline.
- Always log: git SHA, Hydra config, hardware fingerprint, seed, timestamp.
- Embeddings, raw images, and reports are NEVER pushed to W&B; only metrics
  and resolved configs. This is enforced by API: the public surface only
  exposes :meth:`RunContext.log_metrics` and :meth:`RunContext.log_summary`.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from radembedbench.utils.hardware import HardwareFingerprint, capture_hardware
from radembedbench.utils.logging import get_logger

logger = get_logger(__name__)


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=2
            )
            .decode()
            .strip()
        )
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return "unknown"


def _git_dirty() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, timeout=2
        )
        return bool(out.strip())
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return False


@dataclass
class RunContext:
    """Tracking context. Returned by :func:`init_run`."""

    name: str
    started_at: str
    git_sha: str
    git_dirty: bool
    hardware: HardwareFingerprint
    config: Mapping[str, Any]
    output_dir: Path
    wandb_run: Any = None
    carbon_tracker: Any = None
    extra: dict[str, Any] = field(default_factory=dict)

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        if self.wandb_run is not None:
            self.wandb_run.log(dict(metrics), step=step)
        for k, v in metrics.items():
            logger.info("metric | %s = %s", k, v)

    def log_summary(self, summary: Mapping[str, Any]) -> None:
        if self.wandb_run is not None:
            for k, v in summary.items():
                self.wandb_run.summary[k] = v
        logger.info("summary | %s", dict(summary))

    def finish(self) -> None:
        if self.carbon_tracker is not None:
            try:
                self.carbon_tracker.stop()
            except Exception as exc:
                logger.warning("codecarbon stop failed: %s", exc)
        if self.wandb_run is not None:
            try:
                self.wandb_run.finish()
            except Exception as exc:
                logger.warning("wandb finish failed: %s", exc)


def init_run(
    *,
    name: str,
    config: Mapping[str, Any],
    output_dir: Path,
    project: str | None = None,
    entity: str | None = None,
    tags: list[str] | None = None,
    enable_wandb: bool = True,
    enable_codecarbon: bool = True,
) -> RunContext:
    """Create a :class:`RunContext` and (best-effort) start W&B + codecarbon.

    ``enable_wandb`` is overridden by ``WANDB_MODE=disabled`` env var, so CI
    and offline runs do not touch the network.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    hw = capture_hardware()
    ctx = RunContext(
        name=name,
        started_at=datetime.now(UTC).isoformat(),
        git_sha=_git_sha(),
        git_dirty=_git_dirty(),
        hardware=hw,
        config=dict(config),
        output_dir=output_dir,
    )

    if enable_wandb and os.environ.get("WANDB_MODE", "").lower() != "disabled":
        try:
            import wandb  # type: ignore[import-not-found]

            ctx.wandb_run = wandb.init(
                project=project or os.environ.get("WANDB_PROJECT", "radembedbench"),
                entity=entity or os.environ.get("WANDB_ENTITY"),
                name=name,
                tags=tags or [],
                config={
                    "config": dict(config),
                    "git_sha": ctx.git_sha,
                    "git_dirty": ctx.git_dirty,
                    "hardware": hw.to_dict(),
                },
                dir=str(output_dir),
            )
        except Exception as exc:
            logger.warning("W&B init failed (continuing offline): %s", exc)

    if enable_codecarbon:
        try:
            from codecarbon import EmissionsTracker  # type: ignore[import-not-found]

            tracker = EmissionsTracker(
                project_name=project or "radembedbench",
                output_dir=str(output_dir),
                log_level="error",
                save_to_file=True,
            )
            tracker.start()
            ctx.carbon_tracker = tracker
        except Exception as exc:
            logger.warning("codecarbon init failed (continuing without): %s", exc)

    return ctx


@contextmanager
def run_context(**kwargs: Any) -> Iterator[RunContext]:
    """Context-manager sugar around :func:`init_run`."""
    ctx = init_run(**kwargs)
    try:
        yield ctx
    finally:
        ctx.finish()
