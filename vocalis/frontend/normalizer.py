"""Text normalization: the first stage of the frontend.

Turns arbitrary input text into a clean, lowercase string containing only
letters, spaces, apostrophes and a small set of punctuation marks, with numbers
and abbreviations spelled out.
"""

from __future__ import annotations

import re
import unicodedata

from vocalis.frontend.abbreviations import expand_abbreviations
from vocalis.frontend.numbers import expand_numbers

_WHITESPACE_RE = re.compile(r"\s+")
_KEEP_WITH_PUNCT = re.compile(r"[^a-z '.,!?\-]+")
_KEEP_PLAIN = re.compile(r"[^a-z ']+")


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


class TextNormalizer:
    """Configurable text cleaner.

    Parameters
    ----------
    lowercase:
        Lowercase the text before any other step.
    numbers:
        Spell out numeric tokens.
    abbreviations:
        Expand known abbreviations.
    keep_punctuation:
        Keep ``, . ! ? -`` so downstream stages can model prosody.
    """

    def __init__(
        self,
        lowercase: bool = True,
        numbers: bool = True,
        abbreviations: bool = True,
        keep_punctuation: bool = True,
    ) -> None:
        self.lowercase = lowercase
        self.numbers = numbers
        self.abbreviations = abbreviations
        self.keep_punctuation = keep_punctuation

    def __call__(self, text: str) -> str:
        if not text:
            return ""
        text = unicodedata.normalize("NFKC", text)
        text = _strip_accents(text)
        if self.lowercase:
            text = text.lower()
        if self.abbreviations:
            text = expand_abbreviations(text)
        if self.numbers:
            text = expand_numbers(text)
        pattern = _KEEP_WITH_PUNCT if self.keep_punctuation else _KEEP_PLAIN
        text = pattern.sub(" ", text)
        return _WHITESPACE_RE.sub(" ", text).strip()
