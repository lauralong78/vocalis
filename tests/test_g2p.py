from vocalis.frontend.g2p import G2P
from vocalis.frontend.phonemes import ARPABET_SET


def test_known_word():
    g2p = G2P()
    assert g2p("hello") == ["HH", "AH0", "L", "OW1"]


def test_two_words():
    g2p = G2P()
    assert g2p("hello world") == ["HH", "AH0", "L", "OW1", "W", "ER1", "L", "D"]


def test_oov_uses_fallback():
    g2p = G2P()
    out = g2p("zzqx")
    assert out
    assert all(p in ARPABET_SET for p in out)


def test_punctuation_preserved():
    g2p = G2P()
    assert "," in g2p("hi, there")


def test_phonemize_word_direct():
    g2p = G2P()
    assert g2p.phonemize_word("speech") == ["S", "P", "IY1", "CH"]
