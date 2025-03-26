import numpy as np

from vocalis.audio.mel import hz_to_mel, mel_filterbank, mel_to_hz


def test_hz_mel_roundtrip():
    hz = np.array([0.0, 100.0, 440.0, 1000.0, 4000.0, 8000.0])
    assert np.allclose(mel_to_hz(hz_to_mel(hz)), hz, atol=1e-3)


def test_filterbank_shape():
    fb = mel_filterbank(22050, 1024, n_mels=80, fmin=0.0, fmax=8000.0)
    assert fb.shape == (80, 513)


def test_filterbank_non_negative():
    fb = mel_filterbank(22050, 1024)
    assert (fb >= 0.0).all()


def test_each_filter_has_a_peak():
    fb = mel_filterbank(22050, 1024, n_mels=80, fmax=8000.0)
    assert (fb.max(axis=1) > 0.0).all()


def test_filters_increase_in_center_frequency():
    fb = mel_filterbank(22050, 1024, n_mels=40)
    peak_bins = fb.argmax(axis=1)
    assert np.all(np.diff(peak_bins) >= 0)
