import numpy as np

from vocalis.audio.features import (
    MelSpectrogram,
    amplitude_to_db,
    db_to_amplitude,
    log_mel_spectrogram,
    mel_spectrogram,
)
from vocalis.config import AudioConfig


def test_mel_shape(sine_wave):
    y, _ = sine_wave
    mel = mel_spectrogram(y)
    assert mel.shape[0] == 80


def test_mel_non_negative(sine_wave):
    y, _ = sine_wave
    assert (mel_spectrogram(y) >= 0.0).all()


def test_low_tone_energy_in_low_bands(sine_wave):
    y, _ = sine_wave  # 220 Hz tone
    mel = mel_spectrogram(y)
    band_energy = mel.mean(axis=1)
    assert band_energy[:20].sum() > band_energy[40:].sum()


def test_log_compression_roundtrip():
    x = np.array([1.0, 2.0, 0.5, 10.0])
    assert np.allclose(db_to_amplitude(amplitude_to_db(x)), x, atol=1e-6)


def test_custom_config_changes_bands():
    cfg = AudioConfig(n_mels=40)
    mel = MelSpectrogram(cfg)(np.zeros(8192))
    assert mel.shape[0] == 40


def test_log_mel_shape(sine_wave):
    y, _ = sine_wave
    assert log_mel_spectrogram(y).shape[0] == 80
