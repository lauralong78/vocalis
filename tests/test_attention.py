import pytest

torch = pytest.importorskip("torch")

from vocalis.models.attention import MultiHeadAttention  # noqa: E402


def test_mha_output_shape():
    mha = MultiHeadAttention(d_model=32, n_heads=4)
    out = mha(torch.randn(2, 7, 32))
    assert out.shape == (2, 7, 32)


def test_mha_with_key_padding_mask():
    mha = MultiHeadAttention(16, 2)
    x = torch.randn(1, 5, 16)
    mask = torch.tensor([[False, False, False, True, True]])
    out = mha(x, key_padding_mask=mask)
    assert out.shape == (1, 5, 16)
    assert torch.isfinite(out).all()


def test_d_model_must_divide_heads():
    with pytest.raises(ValueError):
        MultiHeadAttention(10, 3)
