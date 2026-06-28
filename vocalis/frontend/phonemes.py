"""ARPAbet phoneme inventory and symbol helpers.

The inventory follows the CMU Pronouncing Dictionary convention: 15 vowels each
carrying a stress marker (0 = no stress, 1 = primary, 2 = secondary) plus 24
stress-less consonants. A handful of special symbols and punctuation marks round
out the set used by the tokenizer.
"""

from __future__ import annotations

# Special control symbols. Order matters: the tokenizer relies on PAD == 0.
PAD = "<pad>"
UNK = "<unk>"
BOS = "<s>"
EOS = "</s>"
SPECIAL_SYMBOLS: tuple[str, ...] = (PAD, UNK, BOS, EOS)

# Base (stress-less) vowels.
_BASE_VOWELS: tuple[str, ...] = (
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
)

CONSONANTS: tuple[str, ...] = (
    "B",
    "CH",
    "D",
    "DH",
    "F",
    "G",
    "HH",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
)

STRESS_MARKS: tuple[str, ...] = ("0", "1", "2")

# Vowels expanded with every stress marker, e.g. "AA0", "AA1", "AA2".
VOWELS: tuple[str, ...] = tuple(f"{v}{s}" for v in _BASE_VOWELS for s in STRESS_MARKS)

# The full ARPAbet symbol set used for pronunciations.
ARPABET: tuple[str, ...] = VOWELS + CONSONANTS
ARPABET_SET: frozenset[str] = frozenset(ARPABET)

# Punctuation preserved through the frontend so prosody cues survive.
PUNCTUATION: tuple[str, ...] = (",", ".", "!", "?", "-")


def is_vowel(symbol: str) -> bool:
    """True if ``symbol`` is a vowel (with or without a stress marker)."""
    return symbol in _BASE_VOWELS or symbol in set(VOWELS)


def has_stress(symbol: str) -> bool:
    """True if ``symbol`` ends with a stress marker."""
    return len(symbol) > 0 and symbol[-1] in STRESS_MARKS


def strip_stress(symbol: str) -> str:
    """Drop a trailing stress marker from a vowel symbol."""
    if has_stress(symbol) and symbol[:-1] in _BASE_VOWELS:
        return symbol[:-1]
    return symbol
