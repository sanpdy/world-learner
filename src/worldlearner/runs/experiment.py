"""Trying several settings of a world, and finding out which of them works best.

An experiment trains one Run for every combination of the values and every seed, one after another,
and measures each at its end. The Runs are like any others. What belongs together is in one file.
"""

import itertools
import json
import secrets
import statistics
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import files, launch, presets
from .record import Run, Status

FOLDER = ".experiments"
EPISODES = 100
MOST = 200
"""Runs in one experiment. More are a mistake in what was typed."""


def values(text: str) -> list[Any]:
    """What `0.001, 0.0003` or `tanh, elu` or `[64], [64, 64]` stand for."""
    try:
        found: Any = json.loads(f"[{text}]")
    except json.JSONDecodeError:
        found = [part.strip() for part in text.split(",") if part.strip()]
    if not found:
        raise ValueError(f"{text!r} holds no values")
    return found


def variants(vary: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Every combination, as the settings that it changes."""
    return [dict(zip(vary, chosen, strict=True)) for chosen in itertools.product(*vary.values())]


def plan(
    root: Path,
    world: str,
    config: Mapping[str, Any],
    vary: Mapping[str, Sequence[Any]],
    *,
    seeds: int = 1,
    name: str = "",
    within: Path | None = None,
) -> Path:
    """Write down an experiment. Every combination is tried out first, so that none fails later."""
    within = within or Path.cwd()
    if not vary:
        raise ValueError("an experiment needs a setting to vary, such as ppo.rate=0.001,0.0003")
    if seeds < 1:
        raise ValueError("an experiment needs at least one seed")
    chosen = variants(vary)
    if len(chosen) * seeds > MOST:
        raise ValueError(f"that would be {len(chosen) * seeds:,} Runs, and {MOST} are the most")
    for variant in chosen:
        launch.try_out(presets.changed(config, variant), within)
    created = datetime.now(UTC)
    path = root / FOLDER / f"{created:%Y%m%d-%H%M%S}-{world.lower()}-{secrets.token_hex(3)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    trials = [
        {"changes": variant, "seed": seed, "run": None, "groups": None}
        for seed in range(seeds)  # all variants once before any a second time
        for variant in chosen
    ]
    about = {
        "id": path.stem,
        "name": name or world,
        "world": world,
        "created": created.isoformat(timespec="milliseconds"),
        "vary": {setting: list(chosen) for setting, chosen in vary.items()},
        "seeds": seeds,
        "config": dict(config),
        "trials": trials,
    }
    files.write_json(path, about)
    return path


def carry_out(
    path: Path,
    train: Callable[[Run], Status],
    *,
    within: Path | None = None,
    report: Callable[[str], None] = lambda text: None,
) -> bool:
    """Train and measure whatever is still missing. False if somebody stopped it."""
    within, root = within or Path.cwd(), path.parents[1]
    lock = files.Lock(_lock(path))
    if not lock.acquire():
        raise ValueError(f"{path.stem} is running already")
    try:
        about = files.read_json(path)
        trials = about["trials"]
        for number, trial in enumerate(trials, 1):
            if trial["groups"] is not None:
                continue
            label = named(trial["changes"])
            report(f"{number} of {len(trials)}: {label}, seed {trial['seed']}")
            config = presets.changed(about["config"], trial["changes"])
            run = Run(root / trial["run"]) if trial["run"] else None
            # One that was stopped goes on from its last Checkpoint, unless somebody deleted it.
            if run is None or not run.folder.exists():
                run = launch.new(root, f"{about['name']} {label}", config, trial["seed"], within)
                trial["run"] = run.id
                files.write_json(path, about)
            if run.status() is not Status.FINISHED and train(run) is not Status.FINISHED:
                return False
            trial |= _measured(run)
            files.write_json(path, about)
    finally:
        lock.release()
    return True


def _measured(run: Run) -> dict[str, Any]:
    checkpoint = run.latest()
    if checkpoint is None:
        raise LookupError(f"{run.id} has no intact Checkpoint")
    world = run.world or {}
    # Among themselves rivals break even, so the strongest player that comes along is the measure.
    rivals = any(group["rivals"] for group in world.get("groups", {}).values())
    against = (world.get("scripted") or ["random"])[-1] if rivals else ""
    results = launch.evaluate(run, checkpoint, episodes=EPISODES, against=against)
    return {
        "groups": launch.summary(results),
        "events": results["events"],
        "against": against,
        "failed_worlds": results["failed_worlds"],
    }


def named(changes: Mapping[str, Any]) -> str:
    """A variant in a few words, such as `rate=0.001 hidden=[64]`."""
    short = {setting.rpartition(".")[2] for setting in changes}
    names = {s: s.rpartition(".")[2] if len(short) == len(changes) else s for s in changes}
    return " ".join(f"{names[s]}={_plain(value)}" for s, value in changes.items())


def _plain(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, separators=(",", ":"))


def standing(path: Path) -> dict[str, Any]:
    """The experiment, how far it is, and its variants with the best first."""
    # Look before and after, or one that ends in between looks interrupted.
    held = files.Lock(_lock(path)).held() if _lock(path).exists() else False
    about = files.read_json(path)
    trials = about["trials"]
    done = [trial for trial in trials if trial["groups"] is not None]
    state = "running" if held else "interrupted"
    state = "finished" if len(done) == len(trials) else state
    rows: list[dict[str, Any]] = []
    for changes in variants(about["vary"]):
        mine = [trial for trial in done if trial["changes"] == changes]
        groups: dict[str, dict[str, Any]] = {}
        for group in mine[0]["groups"] if mine else ():
            found = [t["groups"][group] for t in mine if group in t["groups"]]
            by = "score" if all("score" in one for one in found) else "return"
            each = [one[by] for one in found]
            low, high = min(each), max(each)
            groups[group] = {"by": by, "mean": statistics.fmean(each), "low": low, "high": high}
        runs = [t["run"] for t in trials if t["changes"] == changes and t["run"]]
        rows.append({"changes": changes, "name": named(changes), "groups": groups, "runs": runs})
    rows.sort(key=lambda row: -_worth(row["groups"]))
    return {
        **{key: about[key] for key in ("id", "name", "world", "created", "vary", "seeds")},
        "state": state,
        "done": len(done),
        "count": len(trials),
        "running": next((t["run"] for t in trials if t["run"] and t["groups"] is None), None),
        "against": next((t["against"] for t in done), ""),
        "rows": rows,
        "advice": _advice(about, rows, state),
    }


def _worth(groups: Mapping[str, Mapping[str, Any]]) -> float:
    """The first group that the world names decides."""
    return next((group["mean"] for group in groups.values()), float("-inf"))


def _advice(about: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], state: str) -> str:
    """What can be said about the best variant, and what cannot."""
    if state != "finished" or len(rows) < 2:
        return ""
    if len(rows[0]["groups"]) > 1:
        return "There are several groups of agents. The order follows the first one."
    if any(name.startswith("environment.settings.") for name in about["vary"]):
        return "The rules differ, so a higher return can also mean that the world is easier."
    if any(name.startswith("reward_weights.") for name in about["vary"]):
        return "The returns are those that the world pays, without the changed weights."
    if about["seeds"] == 1:
        return "One seed each: small differences can be luck. Try the best ones with more seeds."
    first, second = (next(iter(row["groups"].values())) for row in rows[:2])
    if first["low"] <= second["high"]:
        return "The best two overlap, so either may be better. More seeds would tell."
    return f"{rows[0]['name']} was better with every seed than the next one was with any."


def experiments(root: Path) -> list[Path]:
    """Newest first."""
    return sorted((root / FOLDER).glob("*.json"), reverse=True)


def _lock(path: Path) -> Path:
    return path.with_suffix(".lock")
