"""Command-line interface for vocalis."""

from __future__ import annotations

import argparse
from typing import Optional

from vocalis.version import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vocalis",
        description="Neural text-to-speech and vocoder toolkit.",
    )
    parser.add_argument("--version", action="version", version=f"vocalis {__version__}")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("info", help="print version and default audio config")

    g2p = sub.add_parser("g2p", help="convert text to ARPAbet phonemes")
    g2p.add_argument("text", help="text to phonemize")

    normalize = sub.add_parser("normalize", help="normalize text")
    normalize.add_argument("text", help="text to normalize")

    features = sub.add_parser("features", help="extract a mel-spectrogram from a wav")
    features.add_argument("input", help="input wav file")
    features.add_argument("-o", "--output", default="mel.npy", help="output .npy path")
    features.add_argument("--log", action="store_true", help="apply log compression")

    reconstruct = sub.add_parser("reconstruct", help="analysis-resynthesis via Griffin-Lim")
    reconstruct.add_argument("input", help="input wav file")
    reconstruct.add_argument("-o", "--output", default="recon.wav", help="output wav path")
    reconstruct.add_argument("--iters", type=int, default=60, help="Griffin-Lim iterations")
    return parser


def cmd_info(_: argparse.Namespace) -> int:
    from vocalis.config import AudioConfig

    cfg = AudioConfig()
    print(f"vocalis {__version__}")
    print(
        f"sample_rate={cfg.sample_rate} n_fft={cfg.n_fft} "
        f"hop_length={cfg.hop_length} n_mels={cfg.n_mels}"
    )
    return 0


def cmd_g2p(args: argparse.Namespace) -> int:
    from vocalis.frontend.g2p import G2P

    print(" ".join(G2P()(args.text)))
    return 0


def cmd_normalize(args: argparse.Namespace) -> int:
    from vocalis.frontend.normalizer import TextNormalizer

    print(TextNormalizer()(args.text))
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    import numpy as np

    from vocalis.audio.features import log_mel_spectrogram, mel_spectrogram
    from vocalis.audio.io import read_wav

    y, _ = read_wav(args.input)
    mel = log_mel_spectrogram(y) if args.log else mel_spectrogram(y)
    np.save(args.output, mel)
    print(f"wrote {mel.shape[0]}x{mel.shape[1]} mel to {args.output}")
    return 0


def cmd_reconstruct(args: argparse.Namespace) -> int:
    from vocalis.audio.features import mel_spectrogram
    from vocalis.audio.io import read_wav, write_wav
    from vocalis.vocoders.griffin_lim import GriffinLimVocoder

    y, sr = read_wav(args.input)
    mel = mel_spectrogram(y)
    wav = GriffinLimVocoder(n_iter=args.iters)(mel)
    write_wav(args.output, wav, sr)
    print(f"wrote {len(wav)} samples to {args.output}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "info": cmd_info,
        "g2p": cmd_g2p,
        "normalize": cmd_normalize,
        "features": cmd_features,
        "reconstruct": cmd_reconstruct,
    }
    handler = handlers.get(args.command)
    if handler is None:
        parser.print_help()
        return 1
    return handler(args)
