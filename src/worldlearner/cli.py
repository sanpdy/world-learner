"""The `wl` command."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from worldlearner import doctor, runs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wl", description="Build worlds and train agents.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="report what this machine can do").set_defaults(do=_doctor)

    listing = commands.add_parser("runs", help="list the recorded Runs, newest first")
    listing.set_defaults(do=_runs)
    copying = commands.add_parser("copy", help="copy a Run into another folder of Runs")
    copying.add_argument("run", help="its id, or the start of it")
    copying.add_argument("to", type=Path)
    copying.set_defaults(do=_copy)
    for command in (listing, copying):
        command.add_argument("--root", type=Path, default=Path("runs"), help="default: ./runs")

    arguments = parser.parse_args(argv)
    try:
        return arguments.do(arguments)
    except (LookupError, FileExistsError, runs.Damaged) as error:
        print(f"wl: {error.args[0]}", file=sys.stderr)
        return 1


def _doctor(_: argparse.Namespace) -> int:
    for label, value in doctor.report():
        print(f"{label:<12} {value}")
    return 0


def _runs(arguments: argparse.Namespace) -> int:
    found = runs.entries(arguments.root)
    if not found:
        print(f"no Runs in {arguments.root}")
    width = max((len(entry.id) for entry in found), default=0)
    for entry in found:
        origin = f"  from {entry.parent}" if entry.parent else ""
        print(f"{entry.id:<{width}}  {entry.status:<11}  step {entry.step:,}{origin}")
    return 0


def _copy(arguments: argparse.Namespace) -> int:
    matches = [e.id for e in runs.entries(arguments.root) if e.id.startswith(arguments.run)]
    if len(matches) != 1:
        raise LookupError(f"{len(matches)} Runs in {arguments.root} start with {arguments.run}")
    print(runs.Run(arguments.root / matches[0]).copy(arguments.to).folder)
    return 0
