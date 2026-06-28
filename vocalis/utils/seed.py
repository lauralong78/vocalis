"""Reproducibility helpers.

Seeding ``random``, ``numpy`` and (if installed) ``torch`` from one call keeps
experiments deterministic, which matters when comparing vocoder outputs.
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int = 1234) -> int:
    """Seed the standard RNGs and return the seed for logging convenience."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ModuleNotFoundError:
        pass
    return seed
