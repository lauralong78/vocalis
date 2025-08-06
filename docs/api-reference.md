# API reference

The public surface re-exported from the top-level `vocalis` namespace.

## Configuration

- `AudioConfig(sample_rate=22050, n_fft=1024, hop_length=256, win_length=1024,
  n_mels=80, fmin=0.0, fmax=8000.0, window="hann", center=True, power=1.0,
  mel_floor=1e-5)` — parameters for the audio pipeline.
  - `.n_freqs` — number of one-sided FFT bins (`n_fft // 2 + 1`).
  - `.nyquist` — `sample_rate / 2`.
  - `.to_dict()`, `.from_dict(d)`, `.save(path)`, `.load(path)`.

## Frontend

- `TextNormalizer(lowercase=True, numbers=True, abbreviations=True,
  keep_punctuation=True)` — callable `str -> str`.
- `G2P(lexicon=None, normalizer=None, fallback=None)` — callable
  `str -> list[str]`; also `.phonemize_word(word)`.
- `Tokenizer(symbols=None)` — `.encode(phonemes, add_bos, add_eos)`,
  `.decode(ids, skip_special)`, `.vocab_size`, `.pad_id`, `.unk_id`,
  `.bos_id`, `.eos_id`.

## Audio

- `stft(y, n_fft=1024, hop_length=256, win_length=None, window="hann",
  center=True) -> np.ndarray`
- `istft(stft_matrix, hop_length=256, win_length=None, window="hann",
  center=True, length=None) -> np.ndarray`
- `MelSpectrogram(config=None)` — callable `waveform -> (n_mels, T)`.
- `mel_spectrogram(y, config=None)`, `log_mel_spectrogram(y, config=None)`
- `read_wav(path) -> (np.ndarray, int)`, `write_wav(path, y, sample_rate)`

## Vocoders

- `Vocoder` — abstract base; `__call__(mel)` and `.sample_rate`.
- `GriffinLimVocoder(config=None, n_iter=60)` — training-free vocoder.

## Pipeline

- `TTSPipeline(vocoder, g2p=None, tokenizer=None, acoustic=None, config=None)`
  - `.text_to_phonemes(text)`, `.text_to_tokens(text, add_bos, add_eos)`
  - `.reconstruct(y)` — analysis-resynthesis
  - `.synthesize(text)` — requires an acoustic model

## Neural models (`vocalis.models`, requires `torch`)

- `models.acoustic.AcousticModel(vocab_size, ...)` — `.forward(...)`, `.infer(tokens)`
- `models.vocoder.Generator(n_mels=80, ...)` — HiFi-GAN generator
- `vocoders.neural.NeuralVocoder(generator, sample_rate=22050, device="cpu")`
