"""A FastSpeech2-style non-autoregressive acoustic model (PyTorch).

Phonemes -> embedding -> FFT encoder -> duration predictor + length regulator
-> FFT decoder -> mel projection -> post-net refinement. Pitch and energy
variance adaptors are intentionally omitted for now.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional, Union

import numpy as np
import torch
from torch import nn

from vocalis.models.duration import LengthRegulator, VariancePredictor
from vocalis.models.layers import FFTBlock, get_mask_from_lengths
from vocalis.models.positional import SinusoidalPositionalEncoding


class PostNet(nn.Module):
    """Conv stack that predicts a residual correction to the coarse mel."""

    def __init__(self, n_mels: int, channels: int = 256, n_layers: int = 5, kernel: int = 5):
        super().__init__()
        padding = (kernel - 1) // 2
        layers: list[nn.Module] = [nn.Conv1d(n_mels, channels, kernel, padding=padding)]
        for _ in range(n_layers - 2):
            layers.append(nn.Conv1d(channels, channels, kernel, padding=padding))
        layers.append(nn.Conv1d(channels, n_mels, kernel, padding=padding))
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(0.1)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = mel.transpose(1, 2)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.dropout(torch.tanh(x))
        return x.transpose(1, 2)


class AcousticModel(nn.Module):
    """Map token ids to a mel-spectrogram."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 2,
        n_layers: int = 4,
        d_inner: int = 1024,
        n_mels: int = 80,
        kernel_size: int = 9,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = SinusoidalPositionalEncoding(d_model)
        self.encoder = nn.ModuleList(
            [FFTBlock(d_model, n_heads, d_inner, kernel_size, dropout) for _ in range(n_layers)]
        )
        self.duration_predictor = VariancePredictor(d_model)
        self.length_regulator = LengthRegulator()
        self.decoder = nn.ModuleList(
            [FFTBlock(d_model, n_heads, d_inner, kernel_size, dropout) for _ in range(n_layers)]
        )
        self.mel_linear = nn.Linear(d_model, n_mels)
        self.postnet = PostNet(n_mels)

    def forward(
        self,
        tokens: torch.Tensor,
        token_lengths: Optional[torch.Tensor] = None,
        durations: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = None
        if token_lengths is not None:
            mask = get_mask_from_lengths(token_lengths, tokens.size(1))

        x = self.pos(self.embedding(tokens))
        for block in self.encoder:
            x = block(x, mask)

        log_duration = self.duration_predictor(x, mask)
        if durations is None:
            durations = torch.clamp(torch.round(torch.exp(log_duration)), min=1).long()
            if mask is not None:
                durations = durations.masked_fill(mask, 0)

        regulated, _ = self.length_regulator(x, durations)
        regulated = self.pos(regulated)
        for block in self.decoder:
            regulated = block(regulated)

        mel = self.mel_linear(regulated)
        mel_post = mel + self.postnet(mel)
        return mel, mel_post, log_duration

    @torch.no_grad()
    def infer(self, tokens: Union[Sequence[int], torch.Tensor]) -> np.ndarray:
        """Run inference on a single token sequence, returning ``(n_mels, T)``."""
        self.eval()
        t = torch.as_tensor(tokens, dtype=torch.long).unsqueeze(0)
        _, mel_post, _ = self.forward(t)
        return mel_post.squeeze(0).transpose(0, 1).cpu().numpy()
