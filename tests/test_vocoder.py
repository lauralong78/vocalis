import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vocalis.models.vocoder import Generator, get_padding  # noqa: E402
from vocalis.vocoders.neural import NeuralVocoder  # noqa: E402


def _tiny_generator() -> "Generator":
    return Generator(
        n_mels=80,
        upsample_rates=(4, 4),
        upsample_kernel_sizes=(8, 8),
        upsample_initial_channel=32,
        resblock_kernel_sizes=(3, 7),
        resblock_dilation_sizes=((1, 3), (1, 3)),
    )


def test_get_padding():
    assert get_padding(3, 1) == 1
    assert get_padding(7, 1) == 3


def test_generator_upsamples_by_product_of_rates():
    gen = _tiny_generator()
    wav = gen(torch.randn(1, 80, 5))
    assert wav.shape == (1, 1, 80)  # 5 * 4 * 4
    assert torch.isfinite(wav).all()


def test_neural_vocoder_adapter():
    voc = NeuralVocoder(_tiny_generator(), sample_rate=22050)
    out = voc(np.random.default_rng(0).normal(size=(80, 5)).astype("float32"))
    assert out.ndim == 1
    assert out.shape[0] == 80
    assert voc.sample_rate == 22050
