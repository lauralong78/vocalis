import pytest

torch = pytest.importorskip("torch")

from vocalis.models.layers import (  # noqa: E402
    FFTBlock,
    PositionwiseFeedForward,
    get_mask_from_lengths,
)


def test_fft_block_shape():
    block = FFTBlock(d_model=32, n_heads=4, d_inner=64, kernel_size=3)
    out = block(torch.randn(2, 9, 32))
    assert out.shape == (2, 9, 32)


def test_mask_from_lengths():
    mask = get_mask_from_lengths(torch.tensor([3, 5]), 5)
    assert mask.shape == (2, 5)
    assert mask[0].tolist() == [False, False, False, True, True]
    assert mask[1].tolist() == [False] * 5


def test_fft_block_zeros_padding():
    block = FFTBlock(16, 2, 32, 3)
    x = torch.randn(1, 4, 16)
    mask = torch.tensor([[False, False, True, True]])
    out = block(x, mask)
    assert torch.allclose(out[0, 2], torch.zeros(16))


def test_feed_forward_shape():
    ffn = PositionwiseFeedForward(16, 32, 3)
    assert ffn(torch.randn(2, 5, 16)).shape == (2, 5, 16)
