"""A deliberately naive letter-to-sound fallback for out-of-vocabulary words.

This is *not* a linguistically accurate grapheme-to-phoneme model — it maps each
letter to a single default ARPAbet phone. It exists so the pipeline never fails
on an unknown word; for serious use, train the neural G2P or extend the lexicon.
"""

from __future__ import annotations

# Each letter maps to one or more ARPAbet phones. Vowels default to no stress.
_LETTER_MAP: dict[str, list[str]] = {
    "a": ["AE0"],
    "b": ["B"],
    "c": ["K"],
    "d": ["D"],
    "e": ["EH0"],
    "f": ["F"],
    "g": ["G"],
    "h": ["HH"],
    "i": ["IH0"],
    "j": ["JH"],
    "k": ["K"],
    "l": ["L"],
    "m": ["M"],
    "n": ["N"],
    "o": ["OW0"],
    "p": ["P"],
    "q": ["K"],
    "r": ["R"],
    "s": ["S"],
    "t": ["T"],
    "u": ["AH0"],
    "v": ["V"],
    "w": ["W"],
    "x": ["K", "S"],
    "y": ["IY0"],
    "z": ["Z"],
}


class LetterToSound:
    """Map graphemes to phones one character at a time."""

    def __init__(self, mapping: dict[str, list[str]] | None = None):
        self._map = mapping or _LETTER_MAP

    def predict(self, word: str) -> list[str]:
        phones: list[str] = []
        for ch in word.lower():
            phones.extend(self._map.get(ch, []))
        return phones


_DEFAULT = LetterToSound()


def predict(word: str) -> list[str]:
    """Predict phones for ``word`` using the default mapping."""
    return _DEFAULT.predict(word)
