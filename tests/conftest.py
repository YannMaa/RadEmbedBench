"""Shared pytest fixtures."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _disable_external_trackers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make sure no test ever talks to W&B / codecarbon over the network."""
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("CODECARBON_LOG_LEVEL", "error")
    # Don't pollute the user's HF cache.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("RADEMBEDBENCH_ROOT", os.getcwd())
