"""Mel-scale conversions and (later) the mel filterbank.

The Slaney mel scale matches ``librosa``'s default, so features computed here are
compatible with the wider speech-synthesis ecosystem.
"""

from __future__ import annotations

import numpy as np

# Slaney mel-scale constants.
_F_SP = 200.0 / 3
_MIN_LOG_HZ = 1000.0
_MIN_LOG_MEL = _MIN_LOG_HZ / _F_SP
_LOGSTEP = np.log(6.4) / 27.0


def hz_to_mel(frequencies, htk: bool = False) -> np.ndarray:
    """Convert frequencies in Hz to mel."""
    freqs = np.atleast_1d(np.asarray(frequencies, dtype=float))
    if htk:
        return 2595.0 * np.log10(1.0 + freqs / 700.0)
    mels = freqs / _F_SP
    log_region = freqs >= _MIN_LOG_HZ
    mels[log_region] = _MIN_LOG_MEL + np.log(freqs[log_region] / _MIN_LOG_HZ) / _LOGSTEP
    return mels


def mel_to_hz(mels, htk: bool = False) -> np.ndarray:
    """Convert mel values back to Hz."""
    mels = np.atleast_1d(np.asarray(mels, dtype=float))
    if htk:
        return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    freqs = _F_SP * mels
    log_region = mels >= _MIN_LOG_MEL
    freqs[log_region] = _MIN_LOG_HZ * np.exp(_LOGSTEP * (mels[log_region] - _MIN_LOG_MEL))
    return freqs


def mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float | None = None,
    htk: bool = False,
    norm: str | None = "slaney",
) -> np.ndarray:
    """Build a mel filterbank matrix of shape ``(n_mels, n_fft // 2 + 1)``.

    Multiplying this matrix by a magnitude spectrogram yields a mel-spectrogram.
    """
    if fmax is None:
        fmax = sample_rate / 2.0
    # Frequencies above Nyquist are not representable; clamp so the top filters
    # are not silently empty.
    fmax = min(fmax, sample_rate / 2.0)

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)

    mel_min = hz_to_mel(fmin, htk)[0]
    mel_max = hz_to_mel(fmax, htk)[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points, htk)

    fb = np.zeros((n_mels, n_freqs))
    fdiff = np.diff(hz_points)
    ramps = hz_points[:, None] - fft_freqs[None, :]
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        fb[i] = np.maximum(0.0, np.minimum(lower, upper))

    if norm == "slaney":
        enorm = 2.0 / (hz_points[2 : n_mels + 2] - hz_points[:n_mels])
        fb *= enorm[:, None]
    return fb
