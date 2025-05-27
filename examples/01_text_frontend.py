"""Inspect the text frontend: normalization, G2P, and tokenization.

Run with:

    python examples/01_text_frontend.py
"""

from vocalis import G2P, TextNormalizer, Tokenizer


def main() -> None:
    text = "Hello world! I have 3 cats."

    normalizer = TextNormalizer()
    g2p = G2P()
    tokenizer = Tokenizer()

    phonemes = g2p(text)
    print("input:     ", text)
    print("normalized:", normalizer(text))
    print("phonemes:  ", " ".join(phonemes))
    print("token ids: ", tokenizer.encode(phonemes))


if __name__ == "__main__":
    main()
