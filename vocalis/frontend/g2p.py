"""Grapheme-to-phoneme orchestration.

Combines a text normalizer, a pronunciation lexicon, and a letter-to-sound
fallback into a single callable that turns raw text into a flat list of ARPAbet
phonmemes. Punctuation marks are preserved as their own tokens so downstream
stages can model pauses and prosody.
"""

from __future__ import annotations

import re
from typing import Optional

from vocalis.frontend.letter_to_sound import LetterToSound
from vocalis.frontend.lexicon import Lexicon, load_default_lexicon
from vocalis.frontend.normalizer import TextNormalizer
from vocalis.frontend.phonemes import PUNCTUATION

_PUNCT_SET = set(PUNCTUATION)
_TOKEN_RE = re.compile(r"[a-z']+|[" + re.escape("".join(PUNCTUATION)) + r"]")


class G2P:
    """Convert text to ARPAbet phonemes via lexicon lookup with fallback."""

    def __init__(
        self,
        lexicon: Optional[Lexicon] = None,
        normalizer: Optional[TextNormalizer] = None,
        fallback: Optional[LetterToSound] = None,
    ):
        self.lexicon = lexicon if lexicon is not None else load_default_lexicon()
        self.normalizer = normalizer if normalizer is not None else TextNormalizer()
        self.fallback = fallback if fallback is not None else LetterToSound()

    def phonemize_word(self, word: str) -> list[str]:
        """Phonemize a single word: lexicon first, then letter-to-sound."""
        phones = self.lexicon.lookup(word)
        if phones is not None:
            return phones
        return self.fallback.predict(word)

    def __call__(self, text: str) -> list[str]:
        text = self.normalizer(text)
        out: list[str] = []
        for token in _TOKEN_RE.findall(text):
            if token in _PUNCT_SET:
                out.append(token)
            else:
                out.extend(self.phonemize_word(token))
        return out
