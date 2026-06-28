import numpy as np

from vocalis.audio.features import mel_spectrogram
from vocalis.audio.stft import stft
from vocalis.vocoders.griffin_lim import GriffinLimVocoder, griffin_lim, mel_to_linear


def test_griffin_lim_recovers_magnitude(sine_wave):
    y, _ = sine_wave
    y = y[:8192]
    magnitude = np.abs(stft(y))
    rec = griffin_lim(magnitude, n_iter=60, length=len(y))
    rec_mag = np.abs(stft(rec))[:, : magnitude.shape[1]]
    spectral_convergence = np.linalg.norm(magnitude - rec_mag) / np.linalg.norm(magnitude)
    assert spectral_convergence < 0.2


def test_vocoder_returns_finite_waveform(sine_wave):
    y, _ = sine_wave
    mel = mel_spectrogram(y[:8192])
    voc = GriffinLimVocoder(n_iter=20)
    wav = voc(mel)
    assert wav.ndim == 1
    assert wav.size > 0
    assert np.isfinite(wav).all()


def test_vocoder_sample_rate():
    assert GriffinLimVocoder().sample_rate == 22050


def test_mel_to_linear_non_negative():
    voc = GriffinLimVocoder()
    mel = np.abs(np.random.default_rng(0).normal(size=(80, 10)))
    linear = mel_to_linear(mel, voc._basis)
    assert (linear >= 0.0).all()
    assert linear.shape[0] == 513
