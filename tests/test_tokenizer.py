from vocalis.frontend.phonemes import ARPABET, PUNCTUATION, SPECIAL_SYMBOLS
from vocalis.frontend.tokenizer import Tokenizer


def test_vocab_size():
    t = Tokenizer()
    assert t.vocab_size == len(SPECIAL_SYMBOLS) + len(ARPABET) + len(PUNCTUATION)


def test_pad_is_zero():
    assert Tokenizer().pad_id == 0


def test_roundtrip():
    t = Tokenizer()
    phonemes = ["HH", "AH0", "L", "OW1"]
    assert t.decode(t.encode(phonemes)) == phonemes


def test_unknown_maps_to_unk():
    t = Tokenizer()
    assert t.encode(["NOTAREALPHONE"]) == [t.unk_id]


def test_bos_eos():
    t = Tokenizer()
    ids = t.encode(["B"], add_bos=True, add_eos=True)
    assert ids[0] == t.bos_id
    assert ids[-1] == t.eos_id


def test_decode_skip_special():
    t = Tokenizer()
    ids = t.encode(["B"], add_bos=True, add_eos=True)
    assert t.decode(ids, skip_special=True) == ["B"]
