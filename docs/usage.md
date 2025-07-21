# Usage

## Install

```bash
pip install vocalis            # core, NumPy only
pip install "vocalis[neural]"  # adds PyTorch model architectures
pip install "vocalis[dev]"     # tooling for contributors
```

## Command line

```bash
vocalis info                          # version + default audio config
vocalis normalize "Dr. Smith paid $3" # -> doctor smith paid three dollars
vocalis g2p "hello world"             # -> HH AH0 L OW1 W ER1 L D
vocalis features speech.wav -o mel.npy --log
vocalis reconstruct speech.wav -o recon.wav --iters 80
```

You can also run the module directly with `python -m vocalis ...`.

## Python API

### Text frontend

```python
from vocalis import G2P, TextNormalizer, Tokenizer

g2p = G2P()
phonemes = g2p("Hello world!")        # ['HH', 'AH0', 'L', 'OW1', 'W', 'ER1', 'L', 'D', '!']
ids = Tokenizer().encode(phonemes)
```

### Features and Griffin-Lim resynthesis

```python
import vocalis

y, sr = vocalis.read_wav("speech.wav")
mel = vocalis.mel_spectrogram(y)              # (80, T) linear mel
recon = vocalis.GriffinLimVocoder(n_iter=80)(mel)
vocalis.write_wav("recon.wav", recon, sr)
```

### Pipeline

```python
from vocalis.pipeline import TTSPipeline
from vocalis import GriffinLimVocoder

pipe = TTSPipeline(GriffinLimVocoder())
pipe.text_to_phonemes("hello")        # frontend only
recon = pipe.reconstruct(y)           # analysis-resynthesis
```

### Neural models (requires the `neural` extra)

```python
import torch
from vocalis.models.acoustic import AcousticModel
from vocalis.models.vocoder import Generator

acoustic = AcousticModel(vocab_size=80)
mel = acoustic.infer([10, 11, 12, 13])  # (80, T) numpy, from an untrained model

gen = Generator()
wav = gen(torch.randn(1, 80, 64))       # (1, 1, 64 * 256)
```

No pretrained weights ship with the package, so untrained models produce noise;
they are provided as architectures to train, not as ready-made voices.
