"""vocalis: a modular neural text-to-speech and vocoder toolkit.

The top-level namespace re-exports the dependency-light core: the text frontend,
audio feature extraction, and the Griffin-Lim vocoder. Neural models live under
``vocalis.models`` and require the optional ``torch`` extra.
"""

from vocalis.audio.features import (
    MelSpectrogram,
    log_mel_spectrogram,
    mel_spectrogram,
)
from vocalis.audio.io import read_wav, write_wav
from vocalis.audio.stft import istft, stft
from vocalis.config import AudioConfig
from vocalis.frontend.g2p import G2P
from vocalis.frontend.normalizer import TextNormalizer
from vocalis.frontend.tokenizer import Tokenizer
from vocalis.vocoders.base import Vocoder
from vocalis.vocoders.griffin_lim import GriffinLimVocoder
from vocalis.version import __version__

__all__ = [
    "__version__",
    "AudioConfig",
    "TextNormalizer",
    "G2P",
    "Tokenizer",
    "MelSpectrogram",
    "mel_spectrogram",
    "log_mel_spectrogram",
    "stft",
    "istft",
    "read_wav",
    "write_wav",
    "Vocoder",
    "GriffinLimVocoder",
]
