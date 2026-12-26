"""The `wl` command."""

import argparse
import json
import signal
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from worldlearner import doctor, runs
from worldlearner.kit import templates
from worldlearner.runs import presets

if TYPE_CHECKING:
    from types import FrameType

    from worldlearner.runs import Checkpoint, Run


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        return arguments.do(arguments)
    except (LookupError, OSError, ValueError, runs.Damaged, runs.Unavailable) as error:
        print(f"wl: {error.args[-1] if error.args else error}{_place(error)}", file=sys.stderr)
        return 1
    except Exception as error:
        if place := _place(error):  # a mistake in somebody's world, and not in this program
            print(f"wl: {type(error).__name__}: {error}{place}", file=sys.stderr)
            return 1
        raise


def _place(error: Exception) -> str:
    """The line in a world that an error comes from."""
    from worldlearner.core import blame

    found = blame(error)
    return f" ({found})" if found else ""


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
    command("guide", _guide, "Explain how to make a world, on one page.")
    new = command("new", _new, "Make a new world that already runs, trains and displays.")
    new.add_argument("world", help="its name, which is also the name of its folder")
    new.add_argument(
        "--from",
        dest="template",
        default="runner",
        help="; ".join(f"{name}: {about}" for name, about in templates.TEMPLATES.items()),
    )
    check = command("check", _check, "Look for mistakes in a world.")
    check.add_argument("world")
    dev = command("dev", _studio, "Open the Studio on a world, and play it again as you edit it.")
    dev.add_argument("world")
    preview = command(
        "preview",
        _preview,
        "What the Studio runs to show a world, until its input ends. To see one, use dev.",
        "root",
    )
    preview.add_argument("world")
    preview.add_argument("--out", type=Path, required=True)
    host = command(
        "host",
        _host,
        "What the Studio runs to let a world go on live, until its input ends.",
        *("seed", "root"),
    )
    host.add_argument("world")
    host.add_argument("--by", default="", metavar="RUN@STEP", help="who lives there")
    host.add_argument("--settings", default="{}", help="of the world, as JSON")
    train = command("train", _train, "Train a new Run.", "set", "name", "seed", "root")
    train.add_argument("what", help="a world, cartpole, or a .json file with settings")
    train.add_argument(
        "--show", action="store_true", help="list every setting and its value, without training"
    )
    command("resume", _resume, "Continue a Run that was interrupted or stopped.", "run", "root")
    command("stop", _stop, "Ask a Run to save and stop, wherever it is running.", "run", "root")
    studio = command("studio", _studio, "Open the Studio.")
    for one in (studio, dev):
        _ARGUMENTS["root"](one)
        one.add_argument("--port", type=int, default=0, help="default: any free one")
        one.add_argument("--no-browser", action="store_true", help="only print the address")
    command(
        "fork",
        _fork,
        "Train a new Run from a Checkpoint, with changed settings. It counts its steps from 0.",
        *("run", "checkpoint", "set", "name", "seed", "root"),
    )
    evaluate = command(
        "evaluate",
        _evaluate,
        "Measure a Checkpoint, next to an agent that acts at random.",
        *("run", "checkpoint", "seed", "root"),
    )
    evaluate.add_argument("--episodes", type=int, default=100)
    evaluate.add_argument(
        "--sample",
        action=argparse.BooleanOptionalAction,
        help="draw actions as in training, and not the most likely (default: only for rivals)",
    )
    evaluate.add_argument(
        "--record", type=int, default=0, metavar="N", help="keep the first N episodes as replays"
    )
    evaluate.add_argument(
        "--against",
        default="",
        metavar="WHO",
        help="play matches with random, a scripted player of the world, or RUN@STEP",
    )
    rate = command(
        "rate",
        _rate,
        "Let the Checkpoints of a Run play each other and everybody else, and rate them.",
        *("run", "seed", "root"),
    )
    rate.add_argument("--games", type=int, default=40, help="for each pair (default: 40)")
    rate.add_argument(
        "--with",
        dest="others",
        action="append",
        default=[],
        metavar="RUN@STEP",
        help="somebody else who takes part. Can be repeated",
    )
    command("runs", _runs, "List the recorded Runs, newest first.", "root")
    copying = command("copy", _copy, "Copy a Run into another folder of Runs.", "run", "root")
    copying.add_argument("to", type=Path)
    return parser


_ARGUMENTS: dict[str, Callable[[argparse.ArgumentParser], object]] = {
    "root": lambda p: p.add_argument(
        "--root", type=Path, default=Path("runs"), help="the folder with Runs (default: ./runs)"
    ),
    "run": lambda p: p.add_argument("run", help="its id, the start of it, its name, or 'last'"),
    "checkpoint": lambda p: p.add_argument(
        "--checkpoint", type=int, metavar="STEP", help="default: the last. 0 is before training"
    ),
    "seed": lambda p: p.add_argument("--seed", type=int, default=0),
    "name": lambda p: p.add_argument("--name", help="what to call the new Run"),
    "set": lambda p: p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="change a setting, such as ppo.rate=0.001. Can be repeated. train --show lists them",
    ),
}


def _guide(_: argparse.Namespace) -> int:
    print((Path(templates.__file__).parents[1] / "guide.txt").read_text("utf-8"), end="")
    return 0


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


def _new(arguments: argparse.Namespace) -> int:
    name = presets.free_name(arguments.world)
    templates.copy(arguments.template, Path(name))
    print(f"{Path(name, presets.CODE)} holds the rules. Next:")
    print(f"  wl dev {name}      see it, and edit it while it plays")
    print(f"  wl check {name}    look for mistakes")
    print(f"  wl train {name}    teach its agent")
    print("  wl guide      how worlds are made, on one page")
    return 0


def _check(arguments: argparse.Namespace) -> int:
    from worldlearner.runs import preview

    _use_few_threads()
    settings = preview.saved_settings(arguments.world, Path.cwd())
    report = preview.check(arguments.world, Path.cwd(), settings)
    for problem in report.problems:
        print(problem)
        if problem.fix:
            print(f"  likely fix: {problem.fix}")
    if report.ok:
        endings = report.seen.get("world endings", 0)
        print(f"no problems found in {endings} finished episodes")
        if not endings:
            print("  so what happens at the end of one was not tested")
    return not report.ok


def _preview(arguments: argparse.Namespace) -> int:
    from worldlearner.runs import preview

    _use_few_threads()
    preview.watch(arguments.world, Path.cwd(), arguments.root, arguments.out)
    return 0


def _host(arguments: argparse.Namespace) -> int:
    from worldlearner.runs import session

    _use_few_threads()
    session.host(
        arguments.world,
        Path.cwd(),
        arguments.root,
        by=arguments.by,
        settings=json.loads(arguments.settings),
        seed=arguments.seed,
    )
    return 0


def _train(arguments: argparse.Namespace) -> int:
    from worldlearner.runs import launch

    if arguments.what.endswith(".json"):
        config = json.loads(Path(arguments.what).read_text(encoding="utf-8"))
    else:
        config = presets.config(arguments.what, Path.cwd())
    name = arguments.name or Path(arguments.what).stem
    changed = _changed(config, arguments.set)
    if arguments.show:
        print(json.dumps(launch.complete_settings(changed, Path.cwd()), indent=2))
        return 0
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
    world = getattr(arguments, "world", "")
    if world:
        presets.config(world, Path.cwd())  # says so if there is none
    serve(arguments.root, port=arguments.port, browser=not arguments.no_browser, world=world)
    return 0


def _fork(arguments: argparse.Namespace) -> int:
    from worldlearner.runs import launch

    run = _find_run(arguments)
    config = _changed(run.config, arguments.set)
    name, checkpoint = arguments.name or run.name, _find_checkpoint(run, arguments)
    forked = launch.fork(run, checkpoint, name, config, arguments.seed)
    more = forked.config["steps"]
    about = f"continues what {run.id} knew at step {checkpoint.step:,}, for {more:,} more steps"
    return _work(forked, about)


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
        compare=True,
        against=_rival(arguments, arguments.against),
    )
    own = "sampled" if results["sample"] else "most likely"
    ways = {own: launch.summary(results), **results["compared"]}
    for group, returns in results["returns"].items():
        met = f" against {results['against']}" if results["against"] else ""
        print(f"{group}: {len(returns)} agents at step {results['step']:,}{met}")
        rows = [(way, found[group]) for way, found in ways.items() if group in found]
        terms = list(results["terms"][group])
        wins = ["score"] if group in results["scores"] else []
        print(_row("actions", [*wins, "return", "spread", "lowest", "ticks", *terms]))
        for way, row in rows:
            main = [f"{row[k]:.1f}" for k in ("return", "spread", "lowest")]
            paid = [f"{row['terms'][term]:.2f}" for term in terms]
            score = [f"{100 * row['score']:.0f} %"] if wins else []
            print(_row(way, [*score, *main, f"{row['ticks']:.0f}", *paid]))
    for name in results["replays"]:
        print(run.folder / "replays" / name)
    for problem in ("failed_worlds", "unfinished_worlds"):
        if results[problem]:
            print(f"{problem.replace('_', ' ')}: {results[problem]}")
    return 0


def _rate(arguments: argparse.Namespace) -> int:
    from worldlearner.runs import launch

    _use_few_threads()
    run = _find_run(arguments)
    others = [_rival(arguments, who) for who in arguments.others]
    if wrong := [who for who in others if isinstance(who, str)]:
        raise ValueError(f"{wrong[0]} takes part anyway, or is not of the form RUN@STEP")
    met = [who for who in others if not isinstance(who, str)]
    results = launch.rate(run, games=arguments.games, others=met, seed=arguments.seed)
    for player in sorted(results["players"], key=lambda player: -player["rating"]):
        print(f"{player['rating']:>6.0f}  {player['name']}")
    return 0


def _rival(arguments: argparse.Namespace, who: str) -> "str | tuple[Run, Checkpoint]":
    """RUN@STEP as a Checkpoint, and every other name as it is."""
    wanted, at, step = who.rpartition("@")
    if not at:
        return who
    if not step.isdecimal():
        raise ValueError(f"{who!r} is not of the form RUN@STEP")
    found = argparse.Namespace(root=arguments.root, run=wanted, checkpoint=int(step))
    run = _find_run(found)
    return run, _find_checkpoint(run, found)


def _row(label: str, cells: Sequence[str]) -> str:
    return f"  {label:<16}" + "".join(f" {cell:>9}" for cell in cells)


def _use_few_threads() -> None:
    """Networks this small do not gain from more, and would slow everything else down."""
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))


def _find_run(arguments: argparse.Namespace) -> "Run":
    entries, wanted = runs.entries(arguments.root), arguments.run
    found = [entry.id for entry in entries]
    matches = found[:1] if wanted == "last" else []
    matches = matches or [run for run in found if run.startswith(wanted)]
    matches = matches or [entry.id for entry in entries if entry.name == wanted]
    if not matches:
        raise LookupError(f"there is no Run {wanted} in {arguments.root}. wl runs lists them")
    if len(matches) > 1:
        raise LookupError(f"{wanted} could be any of {', '.join(matches)}")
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


def _work(run: "Run", about: str = "") -> int:
    """Train in the foreground. Ctrl+C finishes the update, saves and stops; twice stops at once."""
    from worldlearner.runs import launch

    _use_few_threads()
    print(run.id, flush=True)  # first, because the Studio reads it
    if about:
        print(about, flush=True)
    asked = False

    def ask(_: int, frame: "FrameType | None") -> None:
        nonlocal asked
        asked = True
        print("stopping after this update", flush=True)
        signal.signal(signal.SIGINT, signal.default_int_handler)

    printed = time.monotonic()
    steps = run.config["steps"]

    broken = 0
    latest: dict[str, str] = {}  # long episodes do not end in every update

    def report(step: int, values: Mapping[str, float]) -> None:
        nonlocal printed, broken
        broken += int(values["failed_worlds"])
        ends = "/return", "_random"
        latest.update({k: f"{k} {v:.1f}" for k, v in values.items() if k.endswith(ends)})
        if time.monotonic() - printed >= 1:
            printed = time.monotonic()
            speed = values["steps_per_second"]
            left = f"{max(0, steps - step) / speed:,.0f} s left"
            about = [f"step {step:,} of {steps:,}", *latest.values()]
            if broken:
                about.append(f"WARNING: simulations broke down {broken:,} times")
            print("  ".join([*about, f"{speed:,.0f} steps/s", left]), flush=True)

    before = signal.signal(signal.SIGINT, ask)
    try:
        status = launch.train(run, stop=lambda: asked, report=report)
    finally:
        signal.signal(signal.SIGINT, before)
    print(status)
    if status is runs.Status.FINISHED:
        root = run.folder.parent
        place = "" if root == Path("runs") else f" --root {root}"
        print(f"  wl evaluate {run.id}{place}    how good it is, next to acting at random")
    return 0
