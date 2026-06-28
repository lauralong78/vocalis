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


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        return cmd_info(args)
    if args.command == "g2p":
        return cmd_g2p(args)
    if args.command == "normalize":
        return cmd_normalize(args)
    parser.print_help()
    return 1
