# Design notes

A few decisions that shaped the library, and the reasoning behind them.

## A dependency-light core

The frontend and audio pipeline depend only on NumPy. Anything that needs
PyTorch lives under `vocalis.models` behind the `neural` extra. This keeps
`pip install vocalis` small, makes the core importable in constrained
environments, and lets the test matrix run fast — the heavy torch tests run in
a single dedicated CI job and skip automatically when torch is absent.

## Slaney mel scale

The mel filterbank uses the Slaney (auditory) formula with Slaney-style area
normalization, matching `librosa`'s defaults. Features extracted here therefore
line up with the conventions used by most published checkpoints, so the
pipeline can interoperate with externally trained models.

## Griffin-Lim as the default vocoder

Griffin-Lim requires no training and produces audible output from a real
mel-spectrogram, which makes analysis-resynthesis work out of the box. The
overlap-add ISTFT is normalized by the squared window, so reconstruction is
near-exact wherever frames overlap. For mel inversion we use the pseudo-inverse
of the filterbank — lossy, but good enough to seed the phase iterations.

## The letter-to-sound fallback is deliberately naive

The OOV fallback maps each letter to a single default phone. It is not meant to
be accurate; it exists so the pipeline never crashes on an unknown word. Serious
use should extend the lexicon or train the neural G2P. This trade-off keeps the
zero-dependency path honest rather than pretending to solve G2P.

## No pretrained weights

The neural acoustic model and vocoder are architectures, not trained voices. We
ship them so people can study and train them, and we are explicit that untrained
models output noise — better than implying a working voice that does not exist.

## Real-time STFT, not a frozen feature cache

Features are computed on demand from a single `AudioConfig`. Centralizing the
parameters avoids the classic mismatch where training and inference use subtly
different hop or window settings.
