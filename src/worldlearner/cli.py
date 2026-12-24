"""The `wl` command."""

import argparse
from collections.abc import Sequence

from worldlearner import doctor


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wl", description="Build worlds and train agents.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="report what this machine can do")
    parser.parse_args(argv)
    for label, value in doctor.report():
        print(f"{label:<12} {value}")
    return 0
