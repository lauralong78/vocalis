# vocalis

A small, hackable toolkit for **neural text-to-speech and vocoding** in Python.

`vocalis` gives you the building blocks of a TTS pipeline as clean, independently
testable pieces: a text frontend (normalization → grapheme-to-phoneme →
tokenization), an audio feature stack (STFT, mel filterbanks, log-mel features),
and vocoders (a training-free Griffin-Lim baseline today, neural models behind an
optional extra). The dependency-light core needs only NumPy.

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

## Status

Early days — the frontend and audio pipeline are solid and well tested; the
neural acoustic model and HiFi-GAN vocoder are usable architectures but ship
without pretrained weights.
