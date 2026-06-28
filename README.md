# vocalis

[![CI](https://github.com/lauralong78/vocalis/actions/workflows/ci.yml/badge.svg)](https://github.com/lauralong78/vocalis/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)

A small, hackable toolkit for **neural text-to-speech and vocoding** in Python.

`vocalis` gives you the building blocks of a TTS pipeline as clean, independently
testable pieces — a text frontend, an audio feature stack, and vocoders — with a
dependency-light core that needs only NumPy. PyTorch model architectures live
behind an optional extra.

## Features

- 🔤 **Text frontend** — Unicode-aware normalization, number/abbreviation
  expansion, CMUdict-style grapheme-to-phoneme with a letter-to-sound fallback,
  and an ARPAbet tokenizer.
- 🎛️ **Audio DSP in pure NumPy** — STFT/ISTFT with near-exact reconstruction,
  Slaney mel filterbanks, log-mel features, and 16-bit wav I/O.
- 🔁 **Griffin-Lim vocoder** — training-free analysis-resynthesis that works out
  of the box.
- 🧠 **Neural architectures** (optional) — a FastSpeech2-style acoustic model and
  a HiFi-GAN-style generator.
- 🧰 **A real CLI** — `g2p`, `normalize`, `features`, `reconstruct`, `info`.
- ✅ **Tested and typed** — full test suite, ruff, and mypy in CI.

## Install

```bash
pip install vocalis            # core (NumPy only)
pip install "vocalis[neural]"  # adds the PyTorch model architectures
```

## Quickstart

```python
import vocalis

# Text -> phonemes
g2p = vocalis.G2P()
print(g2p("Hello world!"))      # ['HH', 'AH0', 'L', 'OW1', 'W', 'ER1', 'L', 'D', '!']

# Audio -> mel-spectrogram -> audio (Griffin-Lim round trip)
y, sr = vocalis.read_wav("speech.wav")
mel = vocalis.mel_spectrogram(y)
recon = vocalis.GriffinLimVocoder()(mel)
vocalis.write_wav("recon.wav", recon, sr)
```

## Documentation

- [Architecture](docs/architecture.md)
- [Usage guide](docs/usage.md)
- [Design notes](docs/design-notes.md)
- [API reference](docs/api-reference.md)

## Status

The frontend and audio pipeline are solid and well tested. The neural acoustic
model and HiFi-GAN vocoder are usable architectures but ship **without**
pretrained weights — untrained models produce noise, so treat them as something
to train, not a ready-made voice.

## License

MIT — see [LICENSE](LICENSE).
