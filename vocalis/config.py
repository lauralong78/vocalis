"""Configuration objects for audio processing and synthesis.

The :class:`AudioConfig` carries every parameter the STFT / mel pipeline needs.
Defaults follow the widely-used 22.05 kHz / 80-mel convention shared by HiFi-GAN
and FastSpeech2 so that features computed here line up with common checkpoints.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Union

from vocalis.exceptions import ConfigError

PathLike = Union[str, Path]


@dataclass
class AudioConfig:
    """Parameters describing the STFT and mel-spectrogram front end."""

    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float = 8000.0
    window: str = "hann"
    center: bool = True
    power: float = 1.0
    mel_floor: float = 1e-5

    def __post_init__(self) -> None:
        for name in ("sample_rate", "n_fft", "hop_length", "win_length", "n_mels"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"{name} must be positive, got {getattr(self, name)!r}")
        if self.win_length > self.n_fft:
            raise ConfigError(
                f"win_length ({self.win_length}) cannot exceed n_fft ({self.n_fft})"
            )
        if self.fmin < 0:
            raise ConfigError(f"fmin must be non-negative, got {self.fmin}")
        if self.fmax <= self.fmin:
            raise ConfigError(f"fmax ({self.fmax}) must be greater than fmin ({self.fmin})")

    @property
    def n_freqs(self) -> int:
        """Number of frequency bins produced by a one-sided FFT."""
        return self.n_fft // 2 + 1

    @property
    def nyquist(self) -> float:
        return self.sample_rate / 2.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioConfig:
        known = {f.name for f in fields(cls)}
        unexpected = set(data) - known
        if unexpected:
            raise ConfigError(f"unknown config keys: {sorted(unexpected)}")
        return cls(**data)

    def save(self, path: PathLike) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: PathLike) -> AudioConfig:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix in {".yaml", ".yml"}:
            import yaml  # optional dependency

            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        return cls.from_dict(data)
