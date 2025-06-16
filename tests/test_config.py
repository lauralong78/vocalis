import pytest

from vocalis.config import AudioConfig
from vocalis.exceptions import ConfigError


def test_defaults():
    c = AudioConfig()
    assert c.sample_rate == 22050
    assert c.n_fft == 1024
    assert c.hop_length == 256
    assert c.win_length == 1024
    assert c.n_mels == 80
    assert c.n_freqs == 513
    assert c.nyquist == 22050 / 2


def test_invalid_hop_length():
    with pytest.raises(ConfigError):
        AudioConfig(hop_length=0)


def test_win_length_cannot_exceed_n_fft():
    with pytest.raises(ConfigError):
        AudioConfig(win_length=2048, n_fft=1024)


def test_fmax_must_exceed_fmin():
    with pytest.raises(ConfigError):
        AudioConfig(fmin=4000.0, fmax=1000.0)


def test_to_from_dict_roundtrip():
    c = AudioConfig(n_mels=40, fmax=7600.0)
    assert AudioConfig.from_dict(c.to_dict()) == c


def test_save_load_roundtrip(tmp_path):
    c = AudioConfig(n_mels=64, hop_length=200)
    path = tmp_path / "audio.json"
    c.save(path)
    assert AudioConfig.load(path) == c


def test_unknown_key_rejected():
    with pytest.raises(ConfigError):
        AudioConfig.from_dict({"sample_rate": 16000, "bogus": 1})
