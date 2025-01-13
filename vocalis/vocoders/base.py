"""Abstract vocoder interface."""

from __future__ import annotations

import abc

import numpy as np


class Vocoder(abc.ABC):
    """Turns a mel-spectrogram into a time-domain waveform.

    Implementations accept a mel-spectrogram of shape ``(n_mels, n_frames)`` and
    return a 1-D float waveform in ``[-1, 1]``.
    """

    @abc.abstractmethod
    def __call__(self, mel: np.ndarray) -> np.ndarray:
        """Reconstruct a waveform from a mel-spectrogram."""

    @property
    @abc.abstractmethod
    def sample_rate(self) -> int:
        """Sample rate of the waveforms this vocoder produces."""
