"""The end-to-end TTS pipeline: text -> tokens -> mel -> waveform.

The pipeline wires the frontend, an optional acoustic model, and a vocoder
together. The acoustic model is treated as a plain callable mapping token ids to
a mel-spectrogram, so it can be a neural model or a stub in tests.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from vocalis.config import AudioConfig
from vocalis.exceptions import ModelError
from vocalis.frontend.g2p import G2P
from vocalis.frontend.tokenizer import Tokenizer
from vocalis.vocoders.base import Vocoder

AcousticFn = Callable[[list[int]], np.ndarray]


class TTSPipeline:
    """Compose a frontend, (optional) acoustic model, and vocoder."""

    def __init__(
        self,
        vocoder: Vocoder,
        g2p: Optional[G2P] = None,
        tokenizer: Optional[Tokenizer] = None,
        acoustic: Optional[AcousticFn] = None,
        config: Optional[AudioConfig] = None,
    ):
        self.vocoder = vocoder
        self.g2p = g2p or G2P()
        self.tokenizer = tokenizer or Tokenizer()
        self.acoustic = acoustic
        self.config = config or AudioConfig()

    def text_to_phonemes(self, text: str) -> list[str]:
        return self.g2p(text)

    def text_to_tokens(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        phonemes = self.g2p(text)
        return self.tokenizer.encode(phonemes, add_bos=add_bos, add_eos=add_eos)

    def reconstruct(self, y: np.ndarray) -> np.ndarray:
        """Analysis-resynthesis: audio -> mel -> audio via the vocoder.

        This is the honest end-to-end path that works today, since it does not
        depend on a trained acoustic model.
        """
        from vocalis.audio.features import mel_spectrogram

        mel = mel_spectrogram(y, self.config)
        # mel = np.log(mel + 1e-5)  # debug: inspect log-mel range
        return self.vocoder(mel)

    def synthesize(self, text: str) -> np.ndarray:
        """Full text-to-speech: requires an acoustic model to be set."""
        if self.acoustic is None:
            raise ModelError(
                "no acoustic model set; pass acoustic=... to synthesize from text, "
                "or use reconstruct() to resynthesize existing audio"
            )
        tokens = self.text_to_tokens(text)
        mel = self.acoustic(tokens)
        return self.vocoder(mel)
