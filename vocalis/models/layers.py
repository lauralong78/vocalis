"""Feed-Forward Transformer (FFT) block and masking utilities (PyTorch).

The FFT block is the core encoder/decoder unit of FastSpeech-style models:
multi-head self-attention followed by a 1-D convolutional feed-forward network,
each wrapped in a residual connection and layer norm.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from vocalis.models.attention import MultiHeadAttention


def get_mask_from_lengths(lengths: torch.Tensor, max_len: Optional[int] = None) -> torch.Tensor:
    """Build a boolean padding mask, ``True`` at padded positions."""
    if max_len is None:
        max_len = int(lengths.max().item())
    ids = torch.arange(max_len, device=lengths.device)
    return ids[None, :] >= lengths[:, None]


class PositionwiseFeedForward(nn.Module):
    """Two 1-D convolutions with a ReLU in between (no residual here)."""

    def __init__(self, d_model: int, d_inner: int, kernel_size: int = 9, dropout: float = 0.1):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(d_model, d_inner, kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(d_inner, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.transpose(1, 2)
        y = self.conv2(torch.relu(self.conv1(y)))
        return self.dropout(y.transpose(1, 2))


class FFTBlock(nn.Module):
    """Self-attention + conv feed-forward, both residual + layer-normed."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_inner: int,
        kernel_size: int = 9,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_inner, kernel_size, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attended = self.attn(x, key_padding_mask=mask)
        x = self.norm1(x + self.dropout(attended))
        fed = self.ffn(x)
        x = self.norm2(x + fed)
        if mask is not None:
            x = x.masked_fill(mask.unsqueeze(-1), 0.0)
        return x
