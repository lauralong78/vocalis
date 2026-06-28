"""Griffin-Lim phase reconstruction.

Given only a magnitude spectrogram, Griffin-Lim iteratively estimates a
compatible phase by bouncing between the time and frequency domains. It is the
classical, training-free vocoder baseline.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from vocalis.audio.mel import mel_filterbank
from vocalis.audio.stft import istft, stft
from vocalis.config import AudioConfig
from vocalis.vocoders.base import Vocoder

_EPS = 1e-8


def griffin_lim(
    magnitude: np.ndarray,
    n_iter: int = 60,
    hop_length: int = 256,
    win_length: int = 1024,
    n_fft: Optional[int] = None,
    window: str = "hann",
    center: bool = True,
    length: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Reconstruct a waveform from a linear magnitude spectrogram."""
    if n_fft is None:
        n_fft = 2 * (magnitude.shape[0] - 1)
    rng = np.random.default_rng(0) if rng is None else rng

    # All-zero magnitude has no phase to recover; return silence directly
    # instead of dividing by zero when normalizing the estimate.
    if not np.any(magnitude):
        n_samples = length if length is not None else hop_length * (magnitude.shape[1] - 1)
        return np.zeros(max(n_samples, 0))

    n_frames = magnitude.shape[1]
    angles = np.exp(2j * np.pi * rng.random(magnitude.shape))
    spec = magnitude * angles

    def _match_frames(estimate: np.ndarray) -> np.ndarray:
        if estimate.shape[1] >= n_frames:
            return estimate[:, :n_frames]
        pad = n_frames - estimate.shape[1]
        return np.pad(estimate, ((0, 0), (0, pad)))

    for _ in range(n_iter):
        inverse = istft(
            spec,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=center,
            length=length,
        )
        estimate = _match_frames(
            stft(
                inverse,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=center,
            )
        )
        phase = estimate / np.maximum(np.abs(estimate), _EPS)
        spec = magnitude * phase

    return istft(
        spec,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        length=length,
    )


def mel_to_linear(mel: np.ndarray, mel_basis: np.ndarray) -> np.ndarray:
    """Approximate a linear spectrogram from a mel-spectrogram.

    Uses the pseudo-inverse of the mel filterbank and clamps to non-negative
    magnitudes. This is lossy but good enough for Griffin-Lim to work with.
    """
    inverse = np.linalg.pinv(mel_basis)
    return np.maximum(inverse @ mel, 0.0)


class GriffinLimVocoder(Vocoder):
    """A training-free vocoder: mel -> linear magnitude -> Griffin-Lim."""

    def __init__(self, config: Optional[AudioConfig] = None, n_iter: int = 60):
        self.config = config or AudioConfig()
        self.n_iter = n_iter
        self._basis = mel_filterbank(
            self.config.sample_rate,
            self.config.n_fft,
            self.config.n_mels,
            self.config.fmin,
            self.config.fmax,
        )
        self._inverse = np.linalg.pinv(self._basis)

    @property
    def sample_rate(self) -> int:
        return self.config.sample_rate

    def __call__(self, mel: np.ndarray) -> np.ndarray:
        linear = np.maximum(self._inverse @ mel, 0.0)
        cfg = self.config
        return griffin_lim(
            linear,
            n_iter=self.n_iter,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            n_fft=cfg.n_fft,
            window=cfg.window,
            center=cfg.center,
        )
