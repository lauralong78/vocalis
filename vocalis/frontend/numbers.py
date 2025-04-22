"""Spell out integers and simple decimals as English words.

Self-contained (no external ``inflect`` dependency) so the frontend stays light.
Handles non-negative and negative integers, thousands separators, and decimals
read digit-by-digit after a "point".
"""

from __future__ import annotations

import re

_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)
_SCALES = ("", "thousand", "million", "billion", "trillion", "quadrillion")

_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _under_thousand(n: int) -> list[str]:
    words: list[str] = []
    if n >= 100:
        words.append(_ONES[n // 100])
        words.append("hundred")
        n %= 100
    if n >= 20:
        words.append(_TENS[n // 10])
        n %= 10
        if n:
            words.append(_ONES[n])
    elif n > 0:
        words.append(_ONES[n])
    return words


def integer_to_words(n: int) -> str:
    """Spell an integer, e.g. ``integer_to_words(123) == "one hundred twenty three"``."""
    if n == 0:
        return "zero"
    negative = n < 0
    n = abs(n)
    if n // 1000 ** len(_SCALES) > 0:
        # Beyond the named scales we fall back to a plain digit reading.
        return ("minus " if negative else "") + " ".join(_ONES[int(d)] for d in str(n))

    groups: list[int] = []
    while n > 0:
        groups.append(n % 1000)
        n //= 1000

    parts: list[str] = []
    for i in range(len(groups) - 1, -1, -1):
        if groups[i] == 0:
            continue
        parts.extend(_under_thousand(groups[i]))
        if i > 0 and _SCALES[i]:
            parts.append(_SCALES[i])
    words = " ".join(parts)
    return f"minus {words}" if negative else words


def number_to_words(token: str) -> str:
    """Convert a numeric token (optionally with commas / a decimal point)."""
    token = token.replace(",", "")
    if "." in token:
        int_part, frac_part = token.split(".", 1)
        whole = int(int_part) if int_part not in ("", "-") else 0
        int_words = integer_to_words(whole)
        frac_words = " ".join(_ONES[int(d)] for d in frac_part)
        return f"{int_words} point {frac_words}"
    return integer_to_words(int(token))


def expand_numbers(text: str) -> str:
    """Replace every numeric token in ``text`` with its spelled-out form."""
    return _NUMBER_RE.sub(lambda m: number_to_words(m.group()), text)
