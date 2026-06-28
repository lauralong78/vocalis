from vocalis.frontend.lexicon import Lexicon, load_default_lexicon, parse_lexicon


def test_default_has_common_words():
    lex = load_default_lexicon()
    assert "hello" in lex
    assert lex.lookup("hello") == ["HH", "AH0", "L", "OW1"]


def test_lookup_is_case_insensitive():
    lex = load_default_lexicon()
    assert lex.lookup("WORLD") == ["W", "ER1", "L", "D"]


def test_missing_word_returns_none():
    lex = load_default_lexicon()
    assert lex.lookup("zzzqwx") is None
    assert "zzzqwx" not in lex


def test_parse_skips_comments():
    entries = parse_lexicon("# a comment\nCAT K AE1 T\n\n")
    assert entries == {"cat": ["K", "AE1", "T"]}


def test_from_dict_like():
    lex = Lexicon({"cat": ["K", "AE1", "T"]})
    assert lex.lookup("CAT") == ["K", "AE1", "T"]
    assert len(lex) == 1
