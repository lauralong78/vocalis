"""High-level audio features: mel-spectrograms and log compression."""

from __future__ import annotations

from typing import Optional

import numpy as np

from vocalis.audio.mel import mel_filterbank
from vocalis.audio.stft import stft
from vocalis.config import AudioConfig

__all__ = [
    "MelSpectrogram",
    "mel_spectrogram",
    "log_mel_spectrogram",
    "amplitude_to_db",
    "db_to_amplitude",
]


class MelSpectrogram:
    """Callable that turns a waveform into a (linear) mel-spectrogram."""

    def __init__(self, config: Optional[AudioConfig] = None):
        self.config = config or AudioConfig()
        self._basis = mel_filterbank(
            self.config.sample_rate,
            self.config.n_fft,
            self.config.n_mels,
            self.config.fmin,
            self.config.fmax,
        )

    @property
    def mel_basis(self) -> np.ndarray:
        return self._basis

    def __call__(self, y: np.ndarray) -> np.ndarray:
        cfg = self.config
        spec = stft(
            y,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            window=cfg.window,
            center=cfg.center,
        )
        magnitude = np.abs(spec) ** cfg.power
        return self._basis @ magnitude


def mel_spectrogram(y: np.ndarray, config: Optional[AudioConfig] = None) -> np.ndarray:
    """Convenience wrapper that builds a :class:`MelSpectrogram` per call."""
    return MelSpectrogram(config)(y)


def amplitude_to_db(mel: np.ndarray, floor: float = 1e-5) -> np.ndarray:
    """Natural-log dynamic-range compression, as used by HiFi-GAN."""
    return np.log(np.maximum(mel, floor))


def db_to_amplitude(log_mel: np.ndarray) -> np.ndarray:
    """Invert :func:`amplitude_to_db`."""
    return np.exp(log_mel)


def log_mel_spectrogram(y: np.ndarray, config: Optional[AudioConfig] = None) -> np.ndarray:
    """Mel-spectrogram followed by log compression."""
    config = config or AudioConfig()
    mel = mel_spectrogram(y, config)
    return amplitude_to_db(mel, config.mel_floor)
