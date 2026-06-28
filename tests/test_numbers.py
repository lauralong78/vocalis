from vocalis.frontend.numbers import expand_numbers, integer_to_words, number_to_words


def test_single_digits():
    assert integer_to_words(0) == "zero"
    assert integer_to_words(7) == "seven"


def test_teens_and_tens():
    assert integer_to_words(13) == "thirteen"
    assert integer_to_words(42) == "forty two"


def test_hundreds():
    assert integer_to_words(123) == "one hundred twenty three"
    assert integer_to_words(100) == "one hundred"


def test_thousands():
    assert integer_to_words(1234) == "one thousand two hundred thirty four"


def test_negative():
    assert integer_to_words(-5) == "minus five"


def test_decimal():
    assert number_to_words("3.14") == "three point one four"


def test_thousands_separator():
    assert number_to_words("1,000") == "one thousand"


def test_expand_in_sentence():
    assert expand_numbers("I have 3 cats") == "I have three cats"
    assert "thousand" in expand_numbers("there were 2,000 ships")
