"""Exception hierarchy for vocalis.

All exceptions raised by the library subclass :class:`VocalisError`, so callers
can catch everything from the package with a single ``except`` clause.
"""

from __future__ import annotations


class VocalisError(Exception):
    """Base class for all errors raised by vocalis."""


class ConfigError(VocalisError):
    """Raised when a configuration value is missing or inconsistent."""


class FrontendError(VocalisError):
    """Raised for text-frontend problems (normalization, tokenization)."""


class G2PError(FrontendError):
    """Raised when grapheme-to-phoneme conversion fails."""


class AudioError(VocalisError):
    """Raised for audio I/O or DSP problems."""


class VocoderError(VocalisError):
    """Raised when a vocoder cannot reconstruct a waveform."""


class ModelError(VocalisError):
    """Raised for neural-model construction or inference problems."""
