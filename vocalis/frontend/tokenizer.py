"""Map phoneme symbols to integer ids and back."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Optional

from vocalis.frontend.phonemes import (
    ARPABET,
    BOS,
    EOS,
    PAD,
    PUNCTUATION,
    SPECIAL_SYMBOLS,
    UNK,
)


class Tokenizer:
    """Bidirectional mapping between symbols and ids.

    The default vocabulary is ``SPECIAL_SYMBOLS + ARPABET + PUNCTUATION`` with
    ``PAD`` fixed at id 0.
    """

    def __init__(self, symbols: Optional[Sequence[str]] = None):
        if symbols is None:
            symbols = list(SPECIAL_SYMBOLS) + list(ARPABET) + list(PUNCTUATION)
        self.symbols = list(symbols)
        self._sym2id: dict[str, int] = {}
        for index, symbol in enumerate(self.symbols):
            self._sym2id[symbol] = index
        self._id2sym = {index: symbol for symbol, index in self._sym2id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.symbols)

    @property
    def pad_id(self) -> int:
        return self._sym2id[PAD]

    @property
    def unk_id(self) -> int:
        return self._sym2id[UNK]

    @property
    def bos_id(self) -> int:
        return self._sym2id[BOS]

    @property
    def eos_id(self) -> int:
        return self._sym2id[EOS]

    def encode(
        self,
        phonemes: Iterable[str],
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for phoneme in phonemes:
            ids.append(self._sym2id.get(phoneme, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> list[str]:
        special = {self.pad_id, self.bos_id, self.eos_id}
        out: list[str] = []
        for token_id in ids:
            if skip_special and token_id in special:
                continue
            out.append(self._id2sym[token_id])
        return out
