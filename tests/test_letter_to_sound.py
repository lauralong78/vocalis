from vocalis.frontend.letter_to_sound import LetterToSound, predict
from vocalis.frontend.phonemes import ARPABET_SET


def test_predict_cat():
    assert predict("cat") == ["K", "AE0", "T"]


def test_x_expands_to_two_phones():
    assert predict("x") == ["K", "S"]


def test_outputs_are_valid_arpabet():
    phones = predict("synthesize")
    assert phones  # non-empty
    assert all(p in ARPABET_SET for p in phones)


def test_ignores_unknown_characters():
    assert predict("a1b") == ["AE0", "B"]


def test_custom_mapping():
    lts = LetterToSound({"q": ["K", "W"]})
    assert lts.predict("q") == ["K", "W"]
