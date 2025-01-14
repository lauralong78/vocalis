from vocalis.frontend.phonemes import (
    ARPABET,
    CONSONANTS,
    PUNCTUATION,
    SPECIAL_SYMBOLS,
    VOWELS,
    has_stress,
    is_vowel,
    strip_stress,
)


def test_counts():
    assert len(VOWELS) == 45  # 15 base vowels x 3 stress markers
    assert len(CONSONANTS) == 24
    assert len(ARPABET) == 69


def test_no_duplicates():
    assert len(set(ARPABET)) == len(ARPABET)


def test_consonants_have_no_digits():
    assert all(not any(ch.isdigit() for ch in c) for c in CONSONANTS)


def test_specials_distinct_from_arpabet():
    assert set(SPECIAL_SYMBOLS).isdisjoint(set(ARPABET))
    assert set(PUNCTUATION).isdisjoint(set(ARPABET))


def test_stress_helpers():
    assert is_vowel("AA1")
    assert is_vowel("AA")
    assert not is_vowel("B")
    assert has_stress("EH2")
    assert not has_stress("NG")
    assert strip_stress("OW1") == "OW"
    assert strip_stress("S") == "S"
