from vocalis.frontend.normalizer import TextNormalizer


def test_lowercase_and_collapse_whitespace():
    norm = TextNormalizer()
    assert norm("Hello    World") == "hello world"


def test_expands_numbers():
    norm = TextNormalizer()
    assert norm("I have 3 cats") == "i have three cats"


def test_expands_abbreviations():
    norm = TextNormalizer()
    assert norm("Dr. Smith") == "doctor smith"


def test_strips_accents():
    norm = TextNormalizer()
    assert norm("café") == "cafe"


def test_keeps_punctuation_by_default():
    norm = TextNormalizer()
    assert "," in norm("hello, world")


def test_drop_punctuation_when_disabled():
    norm = TextNormalizer(keep_punctuation=False)
    assert "," not in norm("hello, world")


def test_fullwidth_unicode_normalized():
    norm = TextNormalizer()
    assert norm("ＨＥＬＬＯ") == "hello"
