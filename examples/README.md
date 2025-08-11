# Examples

Small, runnable scripts that show how the pieces of `vocalis` fit together.
The core examples need only the base install; examples that build neural models
need the `neural` extra (`pip install "vocalis[neural]"`).

| Script | What it shows | Needs |
| --- | --- | --- |
| `01_text_frontend.py` | Normalize text, convert to phonemes, tokenize | core |
| `02_extract_mel.py` | Extract a log-mel spectrogram from audio | core |
| `03_griffin_lim.py` | Analysis-resynthesis with Griffin-Lim | core |

More examples (building and running the neural models) are added as the library
grows.
