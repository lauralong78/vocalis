"""Multi-head self-attention building blocks (PyTorch)."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


class ScaledDotProductAttention(nn.Module):
    """Standard scaled dot-product attention."""

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        weights = self.dropout(torch.softmax(scores, dim=-1))
        return torch.matmul(weights, value)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with an optional key-padding mask."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        x = x.view(batch, length, self.n_heads, self.d_head)
        return x.transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self._split_heads(self.w_q(x))
        k = self._split_heads(self.w_k(x))
        v = self._split_heads(self.w_v(x))

        mask = None
        if key_padding_mask is not None:
            # (batch, 1, 1, length); broadcast over heads and query positions.
            mask = key_padding_mask[:, None, None, :]

        out = self.attention(q, k, v, mask)
        batch, _, length, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(batch, length, self.n_heads * self.d_head)
        return self.w_o(out)
