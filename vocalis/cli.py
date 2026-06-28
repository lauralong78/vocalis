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


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "info":
        return cmd_info(args)
    parser.print_help()
    return 1
