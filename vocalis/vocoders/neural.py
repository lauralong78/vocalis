"""Adapt a neural generator to the :class:`~vocalis.vocoders.base.Vocoder` API."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from vocalis.vocoders.base import Vocoder

if TYPE_CHECKING:  # pragma: no cover
    from torch import nn


class NeuralVocoder(Vocoder):
    """Wrap a HiFi-GAN-style generator so it accepts NumPy mel-spectrograms."""

    def __init__(self, generator: "nn.Module", sample_rate: int = 22050, device: str = "cpu"):
        self.generator = generator.to(device).eval()
        self._sample_rate = sample_rate
        self.device = device

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def __call__(self, mel: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            tensor = torch.as_tensor(np.asarray(mel), dtype=torch.float32)
            tensor = tensor.unsqueeze(0).to(self.device)
            wav = self.generator(tensor)
        return wav.squeeze().detach().cpu().numpy()
