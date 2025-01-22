"""Expand common English abbreviations to their spoken forms."""

from __future__ import annotations

import re

# Dotted abbreviations handled first because the dots break word boundaries.
_DOTTED = {
    "e.g.": "for example",
    "i.e.": "that is",
    "etc.": "et cetera",
}

ABBREVIATIONS = {
    "mr": "mister",
    "mrs": "missus",
    "ms": "miss",
    "dr": "doctor",
    "prof": "professor",
    "st": "saint",
    "co": "company",
    "corp": "corporation",
    "inc": "incorporated",
    "ltd": "limited",
    "jr": "junior",
    "sr": "senior",
    "vs": "versus",
    "dept": "department",
    "govt": "government",
    "approx": "approximately",
    "min": "minute",
    "sec": "second",
    "hr": "hour",
}

_WORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in ABBREVIATIONS) + r")\.?\b",
    flags=re.IGNORECASE,
)


def expand_abbreviations(text: str) -> str:
    """Replace known abbreviations with their full spoken forms."""
    for dotted, full in _DOTTED.items():
        text = re.sub(re.escape(dotted), full, text, flags=re.IGNORECASE)
    return _WORD_RE.sub(lambda m: ABBREVIATIONS[m.group(1).lower()], text)
