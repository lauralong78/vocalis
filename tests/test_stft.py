import numpy as np

from vocalis.audio.stft import get_window, istft, stft


def test_stft_shape(sine_wave):
    y, _ = sine_wave
    spec = stft(y, n_fft=1024, hop_length=256)
    assert spec.shape[0] == 513
    assert spec.dtype == np.complex128


def test_window_length_and_range():
    win = get_window("hann", 1024)
    assert win.shape == (1024,)
    assert 0.0 <= win.min() <= win.max() <= 1.0


def test_reconstruction(sine_wave):
    y, _ = sine_wave
    spec = stft(y)
    recovered = istft(spec, length=len(y))
    assert recovered.shape == y.shape
    # Interior reconstruction is exact up to float precision.
    assert np.max(np.abs(y[1024:-1024] - recovered[1024:-1024])) < 1e-6


def test_chirp_reconstruction(chirp):
    y, _ = chirp
    recovered = istft(stft(y), length=len(y))
    assert np.mean(np.abs(y - recovered)) < 1e-4


def test_istft_without_length(sine_wave):
    y, _ = sine_wave
    recovered = istft(stft(y))
    assert recovered.ndim == 1
    assert recovered.size > 0


def test_win_length_smaller_than_n_fft(sine_wave):
    y, _ = sine_wave
    spec = stft(y, n_fft=1024, win_length=512, hop_length=128)
    assert spec.shape[0] == 513
