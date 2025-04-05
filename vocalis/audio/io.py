"""Read and write 16-bit PCM mono WAV files using only the standard library."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Union

import numpy as np

from vocalis.exceptions import AudioError

PathLike = Union[str, Path]
_INT16_MAX = 32767


def write_wav(path: PathLike, y: np.ndarray, sample_rate: int) -> None:
    """Write a float waveform in ``[-1, 1]`` as 16-bit PCM."""
    y = np.asarray(y, dtype=np.float64)
    y = np.clip(y, -1.0, 1.0)
    samples = np.round(y * _INT16_MAX).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(samples.tobytes())


def read_wav(path: PathLike) -> tuple[np.ndarray, int]:
    """Read a WAV file, returning a float waveform and its sample rate."""
    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        n_frames = wav.getnframes()
        sample_width = wav.getsampwidth()
        channels = wav.getnchannels()
        raw = wav.readframes(n_frames)
    if sample_width != 2:
        raise AudioError(f"only 16-bit PCM is supported, got {sample_width * 8}-bit")

    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / (_INT16_MAX + 1)
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sample_rate
