"""Deterministic seed setting for Numpy, Python, PyTorch, and CUDA.

Usage::

    from radembedbench.utils import seed_everything
    seed_everything(42, deterministic=True)

When ``deterministic=True`` we additionally set
``torch.use_deterministic_algorithms(True)`` and the CUBLAS workspace env
var, so cuDNN selects deterministic kernels. This costs a small amount of
throughput but is required for reproducible benchmarks.
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, *, deterministic: bool = True) -> int:
    """Seed all RNGs and return the seed (echoed for logging)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
    except ImportError:
        # torch not installed in the lint/test CI image — fine.
        pass

    return seed
