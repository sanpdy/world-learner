"""The `wl` command."""

import argparse
import copy
import json
import signal
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from worldlearner import doctor, runs
from worldlearner.runs import presets

if TYPE_CHECKING:
    from types import FrameType

    from worldlearner.runs import Checkpoint, Run


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        return arguments.do(arguments)
    except (LookupError, OSError, ValueError, runs.Damaged, runs.Unavailable) as error:
        print(f"wl: {error.args[-1] if error.args else error}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wl", description="Build worlds and train agents.")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, do: Callable[[argparse.Namespace], int], about: str, *more: str) -> Any:
        added = commands.add_parser(name, help=about, description=about)
        added.set_defaults(do=do)
        for part in more:
            _ARGUMENTS[part](added)
        return added

    command("doctor", _doctor, "Report what this machine can do.")
    train = command("train", _train, "Train a new Run.", "set", "name", "seed", "root")
    train.add_argument("what", help=f"{', '.join(presets.PRESETS)}, or a .json file with settings")
    command("resume", _resume, "Continue a Run that was interrupted or stopped.", "run", "root")
    command("stop", _stop, "Ask a Run to save and stop, wherever it is running.", "run", "root")
    studio = command("studio", _studio, "Open the Studio.", "root")
    studio.add_argument("--port", type=int, default=0, help="default: any free one")
    studio.add_argument("--no-browser", action="store_true", help="only print the address")
    command(
        "fork",
        _fork,
        "Train a new Run from a Checkpoint, with changed settings.",
        *("run", "checkpoint", "set", "name", "seed", "root"),
    )
    evaluate = command(
        "evaluate", _evaluate, "Measure a Checkpoint.", "run", "checkpoint", "seed", "root"
    )
    evaluate.add_argument("--episodes", type=int, default=100)
    evaluate.add_argument(
        "--sample", action="store_true", help="draw actions instead of taking the most likely one"
    )
    evaluate.add_argument(
        "--record", type=int, default=0, metavar="N", help="keep the first N episodes as replays"
    )
    command("runs", _runs, "List the recorded Runs, newest first.", "root")
    copying = command("copy", _copy, "Copy a Run into another folder of Runs.", "run", "root")
    copying.add_argument("to", type=Path)
    return parser


_ARGUMENTS: dict[str, Callable[[argparse.ArgumentParser], object]] = {
    "root": lambda p: p.add_argument(
        "--root", type=Path, default=Path("runs"), help="the folder with Runs (default: ./runs)"
    ),
    "run": lambda p: p.add_argument("run", help="its id, the start of it, or 'last'"),
    "checkpoint": lambda p: p.add_argument(
        "--checkpoint", type=int, metavar="STEP", help="default: the last one"
    ),
    "seed": lambda p: p.add_argument("--seed", type=int, default=0),
    "name": lambda p: p.add_argument("--name", help="what to call the new Run"),
    "set": lambda p: p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="change a setting, such as ppo.rate=0.001. Can be repeated",
    ),
}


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
    print(_find_run(arguments).copy(arguments.to).folder)
    return 0


def _train(arguments: argparse.Namespace) -> int:
    from worldlearner.runs import launch

    if arguments.what in presets.PRESETS:
        config = copy.deepcopy(presets.PRESETS[arguments.what])
    elif arguments.what.endswith(".json"):
        config = json.loads(Path(arguments.what).read_text(encoding="utf-8"))
    else:
        raise LookupError(f"there is no preset {arguments.what}, only {', '.join(presets.PRESETS)}")
    name = arguments.name or Path(arguments.what).stem
    changed = _changed(config, arguments.set)
    return _work(launch.new(arguments.root, name, changed, arguments.seed))


def _resume(arguments: argparse.Namespace) -> int:
    return _work(_find_run(arguments))


def _stop(arguments: argparse.Namespace) -> int:
    _find_run(arguments).ask_to_stop()
    return 0


def _studio(arguments: argparse.Namespace) -> int:
    try:
        from worldlearner.server import serve
    except ModuleNotFoundError as error:
        raise LookupError(f"the Studio needs {error.name}: uv sync --extra studio") from error
    serve(arguments.root, port=arguments.port, browser=not arguments.no_browser)
    return 0


def _fork(arguments: argparse.Namespace) -> int:
    from worldlearner.runs import launch

    run = _find_run(arguments)
    config = _changed(run.config, arguments.set)
    name = arguments.name or run.name
    return _work(launch.fork(run, _find_checkpoint(run, arguments), name, config, arguments.seed))


def _evaluate(arguments: argparse.Namespace) -> int:
    from worldlearner.runs import launch

    _use_few_threads()
    run = _find_run(arguments)
    results = launch.evaluate(
        run,
        _find_checkpoint(run, arguments),
        episodes=arguments.episodes,
        seed=arguments.seed,
        sample=arguments.sample,
        record=arguments.record,
    )
    for group, returns in results["returns"].items():
        if returns:
            spread = statistics.pstdev(returns)
            print(
                f"{group}: return {statistics.fmean(returns):.1f} (spread {spread:.1f}, lowest "
                f"{min(returns):.1f}) over {len(returns)} agents at step {results['step']:,}"
            )
    for name in results["replays"]:
        print(run.folder / "replays" / name)
    for problem in ("failed_worlds", "unfinished_worlds"):
        if results[problem]:
            print(f"{problem.replace('_', ' ')}: {results[problem]}")
    return 0


def _use_few_threads() -> None:
    """Networks this small do not gain from more, and would slow everything else down."""
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))


def _find_run(arguments: argparse.Namespace) -> "Run":
    found = [entry.id for entry in runs.entries(arguments.root)]
    matches = found[:1] if arguments.run == "last" else []
    matches = matches or [run for run in found if run.startswith(arguments.run)]
    if len(matches) != 1:
        raise LookupError(f"{len(matches)} Runs in {arguments.root} start with {arguments.run}")
    return runs.Run(arguments.root / matches[0])


def _find_checkpoint(run: "Run", arguments: argparse.Namespace) -> "Checkpoint":
    if arguments.checkpoint is None:
        if latest := run.latest():
            return latest
        raise LookupError(f"{run.id} has no intact Checkpoint")
    saved = {checkpoint.step: checkpoint for checkpoint in run.checkpoints()}
    if arguments.checkpoint not in saved:
        raise LookupError(f"there is no Checkpoint {arguments.checkpoint}, only {[*saved]}")
    return saved[arguments.checkpoint]


def _changed(config: dict[str, Any], changes: Sequence[str]) -> dict[str, Any]:
    """Apply changes like `ppo.rate=0.001`. Whether they make sense is checked afterwards."""
    for change in changes:
        path, equals, text = change.partition("=")
        if not equals:
            raise ValueError(f"{change!r} is not NAME=VALUE")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        *parents, name = path.split(".")
        place = config
        for parent in parents:
            inner = place.setdefault(parent, {})
            if not isinstance(inner, dict):
                raise ValueError(f"{path}: {parent} is a single value, not a group")
            place = cast("dict[str, Any]", inner)
        place[name] = value
    return config


def _work(run: "Run") -> int:
    """Train in the foreground. Ctrl+C finishes the update, saves and stops; twice stops at once."""
    from worldlearner.runs import launch

    _use_few_threads()
    print(run.id, flush=True)
    asked = False

    def ask(_: int, frame: "FrameType | None") -> None:
        nonlocal asked
        asked = True
        print("stopping after this update", flush=True)
        signal.signal(signal.SIGINT, signal.default_int_handler)

    printed = time.monotonic()

    def report(step: int, values: Mapping[str, float]) -> None:
        nonlocal printed
        if time.monotonic() - printed >= 1:
            printed = time.monotonic()
            shown = [f"{k} {v:.1f}" for k, v in values.items() if k.endswith("/return")]
            speed = f"{values['steps_per_second']:,.0f} steps/s"
            print("  ".join([f"step {step:,}", *shown, speed]), flush=True)

    before = signal.signal(signal.SIGINT, ask)
    try:
        status = launch.train(run, stop=lambda: asked, report=report)
    finally:
        signal.signal(signal.SIGINT, before)
    print(status)
    return 0
