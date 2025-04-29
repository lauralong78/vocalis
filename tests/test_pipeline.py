import numpy as np
import pytest

from vocalis.exceptions import ModelError
from vocalis.pipeline import TTSPipeline
from vocalis.vocoders.griffin_lim import GriffinLimVocoder


def test_text_to_phonemes():
    pipe = TTSPipeline(GriffinLimVocoder())
    assert pipe.text_to_phonemes("hello") == ["HH", "AH0", "L", "OW1"]


def test_text_to_tokens():
    pipe = TTSPipeline(GriffinLimVocoder())
    ids = pipe.text_to_tokens("hello")
    assert ids and all(isinstance(i, int) for i in ids)


def test_reconstruct(sine_wave):
    y, _ = sine_wave
    pipe = TTSPipeline(GriffinLimVocoder(n_iter=15))
    out = pipe.reconstruct(y[:8192])
    assert out.ndim == 1
    assert out.size > 0
    assert np.isfinite(out).all()


def test_synthesize_requires_acoustic():
    pipe = TTSPipeline(GriffinLimVocoder())
    with pytest.raises(ModelError):
        pipe.synthesize("hello")


def test_synthesize_with_stub_acoustic():
    rng = np.random.default_rng(0)

    def fake_acoustic(tokens):
        return np.abs(rng.normal(size=(80, 20)))

    pipe = TTSPipeline(GriffinLimVocoder(n_iter=10), acoustic=fake_acoustic)
    out = pipe.synthesize("hello world")
    assert out.size > 0
