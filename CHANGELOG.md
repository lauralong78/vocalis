# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-06-28

### Added

- Text frontend: normalizer, number and abbreviation expansion, ARPAbet phoneme
  inventory, CMUdict-style lexicon, letter-to-sound fallback, G2P, and tokenizer.
- Audio DSP: STFT/ISTFT, Slaney mel filterbank, mel-spectrogram features, and
  16-bit wav I/O.
- Griffin-Lim vocoder with a `Vocoder` interface.
- Optional PyTorch models: FastSpeech2-style acoustic model and HiFi-GAN
  generator, plus a neural vocoder adapter.
- `TTSPipeline` and a command-line interface (`g2p`, `normalize`, `features`,
  `reconstruct`, `info`).
