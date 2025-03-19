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
