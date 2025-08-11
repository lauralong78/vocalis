"""Analysis-resynthesis with Griffin-Lim on a generated chirp.

Run with:

    python examples/03_griffin_lim.py
"""

import numpy as np

import vocalis


def main() -> None:
    sr = 22050
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False)
    inst_freq = np.linspace(150.0, 1500.0, t.size)
    y = 0.4 * np.sin(2 * np.pi * inst_freq * t)

    mel = vocalis.mel_spectrogram(y)
    recon = vocalis.GriffinLimVocoder(n_iter=60)(mel)
    vocalis.write_wav("recon.wav", recon, sr)
    print(f"reconstructed {recon.size} samples -> recon.wav")


if __name__ == "__main__":
    main()
