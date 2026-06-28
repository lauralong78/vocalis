"""Extract a log-mel spectrogram from a generated tone.

Run with:

    python examples/02_extract_mel.py
"""

import numpy as np

import vocalis


def main() -> None:
    sr = 22050
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    y = 0.4 * np.sin(2 * np.pi * 220.0 * t)

    mel = vocalis.log_mel_spectrogram(y)
    print("log-mel shape:", mel.shape)
    print("value range: ", round(float(mel.min()), 3), "to", round(float(mel.max()), 3))


if __name__ == "__main__":
    main()
