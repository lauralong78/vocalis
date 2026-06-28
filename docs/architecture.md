# Architecture

`vocalis` is organized as a chain of small, independently testable stages. Each
stage has a narrow responsibility and a plain data contract (NumPy arrays and
Python lists), which keeps the pieces composable and easy to reason about.

```
text ──▶ frontend ──▶ tokens ──▶ acoustic model ──▶ mel ──▶ vocoder ──▶ audio
         (normalize,             (FastSpeech2-style,        (Griffin-Lim or
          g2p, tokenize)          optional torch)            HiFi-GAN)
```

## Packages

| Package | Responsibility |
| --- | --- |
| `vocalis.frontend` | Text normalization, grapheme-to-phoneme, tokenization |
| `vocalis.audio` | STFT/ISTFT, mel filterbanks, feature extraction, wav I/O |
| `vocalis.vocoders` | The `Vocoder` interface and implementations |
| `vocalis.models` | PyTorch model architectures (optional `neural` extra) |
| `vocalis.pipeline` | Glue that wires the stages into a `TTSPipeline` |
| `vocalis.config` | The `AudioConfig` that every audio stage reads |

## Frontend

1. **Normalizer** (`frontend/normalizer.py`) — Unicode NFKC, accent stripping,
   lowercasing, number expansion, abbreviation expansion, punctuation control.
2. **G2P** (`frontend/g2p.py`) — looks each word up in a bundled CMUdict-style
   lexicon, falling back to a naive letter-to-sound model for unknown words.
3. **Tokenizer** (`frontend/tokenizer.py`) — maps ARPAbet symbols and
   punctuation to integer ids, with `PAD` fixed at id 0.

## Audio

The audio stack is pure NumPy. The STFT uses overlap-add with window-squared
normalization, so `istft(stft(x))` reconstructs `x` almost exactly. The mel
filterbank follows the Slaney convention to match the wider ecosystem.

## Models (optional)

The neural models — a FastSpeech2-style acoustic model and a HiFi-GAN-style
generator — live under `vocalis.models` and require `torch`. They are kept out
of the top-level namespace so the core install stays light.

## Why two vocoders

Griffin-Lim needs no training and works today, which makes it the default for
analysis-resynthesis and for getting audible output from real mel-spectrograms.
The neural generator is the architecture you would train for higher quality.
