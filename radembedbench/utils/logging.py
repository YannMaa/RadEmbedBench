"""Console + file logging shared across CLI entry points."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logging(level: str | int = "INFO", log_file: Path | None = None) -> None:
    """Configure the root logger once per process."""
    root = logging.getLogger()
    if root.handlers:
        # Already configured (e.g. Hydra also configures logging).
        for handler in root.handlers:
            handler.setLevel(level)
        root.setLevel(level)
        return

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    root.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fileh = logging.FileHandler(log_file)
        fileh.setFormatter(fmt)
        root.addHandler(fileh)

    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
