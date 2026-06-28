"""Shared pytest fixtures: small deterministic test signals."""

import numpy as np
import pytest

from vocalis.config import AudioConfig


@pytest.fixture
def audio_config() -> AudioConfig:
    return AudioConfig()


@pytest.fixture
def sine_wave() -> tuple[np.ndarray, int]:
    """A 1-second 220 Hz sine at 22.05 kHz."""
    sr = 22050
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    return (0.5 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float64), sr


@pytest.fixture
def chirp() -> tuple[np.ndarray, int]:
    """A 1-second linear chirp from 110 Hz to 2 kHz."""
    sr = 22050
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    inst_freq = np.linspace(110.0, 2000.0, sr)
    return (0.4 * np.sin(2 * np.pi * inst_freq * t)).astype(np.float64), sr
