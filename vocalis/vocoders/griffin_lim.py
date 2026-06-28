"""Griffin-Lim phase reconstruction.

Given only a magnitude spectrogram, Griffin-Lim iteratively estimates a
compatible phase by bouncing between the time and frequency domains. It is the
classical, training-free vocoder baseline.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from vocalis.audio.stft import istft, stft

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
            spec, hop_length=hop_length, win_length=win_length,
            window=window, center=center, length=length,
        )
        estimate = _match_frames(
            stft(inverse, n_fft=n_fft, hop_length=hop_length,
                 win_length=win_length, window=window, center=center)
        )
        phase = estimate / np.maximum(np.abs(estimate), _EPS)
        spec = magnitude * phase

    return istft(
        spec, hop_length=hop_length, win_length=win_length,
        window=window, center=center, length=length,
    )
