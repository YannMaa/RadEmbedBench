"""Hardware fingerprint captured for every run.

Logged to W&B (via :func:`radembedbench.utils.tracking.init_run`) and saved
next to the resolved Hydra config so reviewers can attribute performance
differences to hardware.
"""

from __future__ import annotations

import platform
import socket
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class HardwareFingerprint:
    hostname: str
    platform: str
    python_version: str
    cpu_count: int
    torch_version: str | None
    cuda_available: bool
    cuda_version: str | None
    gpu_names: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _gpu_names_via_smi() -> list[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode()
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return []


def capture_hardware() -> HardwareFingerprint:
    """Best-effort hardware capture. Never raises."""
    import os

    torch_version: str | None = None
    cuda_available = False
    cuda_version: str | None = None
    gpu_names: list[str] = []

    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = getattr(torch.version, "cuda", None)
        if cuda_available:
            gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        pass

    if not gpu_names:
        gpu_names = _gpu_names_via_smi()

    return HardwareFingerprint(
        hostname=socket.gethostname(),
        platform=platform.platform(),
        python_version=platform.python_version(),
        cpu_count=os.cpu_count() or 0,
        torch_version=torch_version,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpu_names=gpu_names,
    )
