import pytest

torch = pytest.importorskip("torch")

from vocalis.models.positional import SinusoidalPositionalEncoding  # noqa: E402


def test_shape_preserved():
    pe = SinusoidalPositionalEncoding(16)
    x = torch.zeros(2, 10, 16)
    out = pe(x)
    assert out.shape == (2, 10, 16)


def test_adds_position_signal():
    pe = SinusoidalPositionalEncoding(16)
    x = torch.zeros(1, 4, 16)
    out = pe(x)
    assert not torch.allclose(out, x)
