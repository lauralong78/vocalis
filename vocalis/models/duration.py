"""Duration prediction and length regulation (PyTorch).

The variance predictor estimates a (log-)duration per input token; the length
regulator expands the encoder output by repeating each frame according to its
duration, turning a phoneme-length sequence into a mel-length sequence.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class VariancePredictor(nn.Module):
    """Two conv layers + a linear projection predicting one scalar per frame."""

    def __init__(
        self,
        d_model: int,
        filter_size: int = 256,
        kernel_size: int = 3,
        dropout: float = 0.5,
    ):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(d_model, filter_size, kernel_size, padding=padding)
        self.norm1 = nn.LayerNorm(filter_size)
        self.conv2 = nn.Conv1d(filter_size, filter_size, kernel_size, padding=padding)
        self.norm2 = nn.LayerNorm(filter_size)
        self.linear = nn.Linear(filter_size, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = torch.relu(self.conv1(x.transpose(1, 2))).transpose(1, 2)
        y = self.dropout(self.norm1(y))
        y = torch.relu(self.conv2(y.transpose(1, 2))).transpose(1, 2)
        y = self.dropout(self.norm2(y))
        out = self.linear(y).squeeze(-1)
        if mask is not None:
            out = out.masked_fill(mask, 0.0)
        return out


class LengthRegulator(nn.Module):
    """Repeat each frame of ``x`` according to integer ``durations``."""

    def forward(
        self, x: torch.Tensor, durations: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        expanded = []
        lengths = []
        for batch_idx in range(x.size(0)):
            repeats = durations[batch_idx].long()
            frames = torch.repeat_interleave(x[batch_idx], repeats, dim=0)
            expanded.append(frames)
            lengths.append(frames.size(0))

        max_len = max(lengths) if lengths else 0
        padded = x.new_zeros(x.size(0), max_len, x.size(2))
        for batch_idx, frames in enumerate(expanded):
            padded[batch_idx, : frames.size(0)] = frames
        return padded, torch.tensor(lengths, device=x.device)
