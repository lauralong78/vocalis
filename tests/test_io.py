import numpy as np
import pytest

from vocalis.audio.io import read_wav, write_wav
from vocalis.exceptions import AudioError


def test_roundtrip(tmp_path, sine_wave):
    y, sr = sine_wave
    path = tmp_path / "tone.wav"
    write_wav(path, y, sr)
    recovered, sr2 = read_wav(path)
    assert sr2 == sr
    assert recovered.shape == y.shape
    # 16-bit quantization error is ~1/32768.
    assert np.max(np.abs(y - recovered)) < 1e-3


def test_clipping(tmp_path):
    path = tmp_path / "loud.wav"
    write_wav(path, np.array([2.0, -2.0, 0.0]), 22050)
    recovered, _ = read_wav(path)
    assert recovered.max() <= 1.0
    assert recovered.min() >= -1.0


def test_rejects_non_16bit(tmp_path):
    import wave

    path = tmp_path / "weird.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)  # 8-bit
        wav.setframerate(22050)
        wav.writeframes(b"\x00\x01\x02")
    with pytest.raises(AudioError):
        read_wav(path)
