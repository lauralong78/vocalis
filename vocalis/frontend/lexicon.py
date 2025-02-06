"""Pronunciation dictionary (lexicon) loading and lookup.

The bundled :func:`load_default_lexicon` reads a small CMUdict-style word list
shipped with the package. Lookups are case-insensitive and return a list of
ARPAbet symbols, or ``None`` when the word is absent.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, Path]


def parse_lexicon(text: str) -> dict[str, list[str]]:
    """Parse CMUdict-style lines into a ``{word: [phonemes]}`` mapping."""
    entries: dict[str, list[str]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith((";", "#")):
            continue
        parts = line.split()
        word = parts[0].lower()
        entries.setdefault(word, parts[1:])
    return entries


class Lexicon:
    """A read-only word-to-pronunciation mapping."""

    def __init__(self, entries: dict[str, list[str]]):
        self._entries = {k.lower(): list(v) for k, v in entries.items()}

    def __contains__(self, word: str) -> bool:
        return word.lower() in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, word: str) -> Optional[list[str]]:
        """Return the pronunciation for ``word`` or ``None`` if unknown."""
        phones = self._entries.get(word.lower())
        return list(phones) if phones is not None else None

    @classmethod
    def from_file(cls, path: PathLike) -> Lexicon:
        text = Path(path).read_text(encoding="utf-8")
        return cls(parse_lexicon(text))


def _default_text() -> str:
    resource = resources.files("vocalis") / "data" / "cmudict_small.txt"
    return resource.read_text(encoding="utf-8")


def load_default_lexicon() -> Lexicon:
    """Load the small pronunciation dictionary bundled with vocalis."""
    return Lexicon(parse_lexicon(_default_text()))
