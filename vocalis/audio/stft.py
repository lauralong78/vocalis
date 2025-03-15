"""Short-time Fourier transform and its inverse, in plain NumPy.

The inverse uses overlap-add with window-squared normalization, which makes
``istft(stft(x))`` reconstruct ``x`` almost exactly wherever frames overlap.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from vocalis.exceptions import AudioError


def hann_window(length: int, periodic: bool = True) -> np.ndarray:
    """A Hann window. ``periodic=True`` (the DFT-even form) is right for STFT."""
    if periodic:
        n = np.arange(length)
        return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / length)
    return np.hanning(length)


def get_window(name: str, length: int) -> np.ndarray:
    """Return a window array by name (``hann`` or ``rect``)."""
    if name in ("hann", "hanning"):
        return hann_window(length, periodic=True)
    if name in ("rect", "boxcar", "none"):
        return np.ones(length)
    raise AudioError(f"unknown window {name!r}")


def _padded_window(name: str, win_length: int, n_fft: int) -> np.ndarray:
    win = get_window(name, win_length)
    if win_length < n_fft:
        left = (n_fft - win_length) // 2
        right = n_fft - win_length - left
        win = np.pad(win, (left, right))
    return win


def stft(
    y: np.ndarray,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: Optional[int] = None,
    window: str = "hann",
    center: bool = True,
) -> np.ndarray:
    """Compute a one-sided STFT, shape ``(n_fft // 2 + 1, n_frames)``."""
    if win_length is None:
        win_length = n_fft
    fft_window = _padded_window(window, win_length, n_fft)
    y = np.asarray(y, dtype=np.float64)
    if center:
        y = np.pad(y, n_fft // 2, mode="reflect")
    if len(y) < n_fft:
        raise AudioError("signal shorter than one frame")

    n_frames = 1 + (len(y) - n_fft) // hop_length
    out = np.empty((n_fft // 2 + 1, n_frames), dtype=np.complex128)
    for i in range(n_frames):
        start = i * hop_length
        frame = y[start : start + n_fft] * fft_window
        out[:, i] = np.fft.rfft(frame, n=n_fft)
    return out


def istft(
    stft_matrix: np.ndarray,
    hop_length: int = 256,
    win_length: Optional[int] = None,
    window: str = "hann",
    center: bool = True,
    length: Optional[int] = None,
) -> np.ndarray:
    """Invert an STFT via overlap-add."""
    n_fft = 2 * (stft_matrix.shape[0] - 1)
    if win_length is None:
        win_length = n_fft
    fft_window = _padded_window(window, win_length, n_fft)
    n_frames = stft_matrix.shape[1]

    expected_len = n_fft + hop_length * (n_frames - 1)
    y = np.zeros(expected_len)
    window_sum = np.zeros(expected_len)
    for i in range(n_frames):
        start = i * hop_length
        frame = np.fft.irfft(stft_matrix[:, i], n=n_fft)
        y[start : start + n_fft] += frame * fft_window
        window_sum[start : start + n_fft] += fft_window**2

    nonzero = window_sum > 1e-10
    y[nonzero] /= window_sum[nonzero]

    if center:
        y = y[n_fft // 2 :]
    if length is not None:
        if len(y) < length:
            y = np.pad(y, (0, length - len(y)))
        y = y[:length]
    return y
