"""Showing how a world plays right now, while somebody edits it."""

import dataclasses
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import torch

from worldlearner.core import (
    DenseEnv,
    HasScripted,
    Report,
    Tensors,
    blame,
    build,
    check_dense,
    complete,
    find,
    forget,
    limits,
    make,
    seeds,
)
from worldlearner.learn import (
    ActorCritic,
    learned,
    make_policies,
    policies_by_group,
    scripted,
)
from worldlearner.learn import watch as let_play
from worldlearner.scene import Recording, scene_of

from . import files, presets
from .checkpoints import Damaged
from .index import entries
from .launch import Training, described, has_rivals, unfit
from .looks import LOOKS
from .record import Run, Status

STATE = "preview.json"
TICKS = 1000
"""The longest episode to show."""


class Outdated(BaseException):
    """Nobody waits for this check any more. It is no mistake of the world, so no `Exception`."""


def check(
    name: str,
    within: Path,
    settings: Mapping[str, Any],
    outdated: Callable[[], bool] = lambda: False,
) -> Report:
    """Run the contract's checks long enough to see an episode end."""

    def watched(worlds: int) -> DenseEnv:
        env = make(name, worlds, settings, within)
        step = env.step

        def go_on(actions: Mapping[str, Tensors]) -> Any:
            if outdated():
                raise Outdated
            return step(actions)

        env.step = go_on
        return env

    env = make(name, 1, settings, within)
    limit = env.spec.max_ticks or 0
    env.close()
    return check_dense(watched, ticks=min(limit + 50, 2000))


def problems(report: Report) -> list[dict[str, Any]]:
    return [dataclasses.asdict(p) | {"fix": p.fix} for p in report.problems]


def explain(error: Exception) -> dict[str, Any]:
    """An error in the shape of a problem."""
    text = (
        error.msg if isinstance(error, SyntaxError) else str(error.args[-1] if error.args else "")
    )
    message = f"{type(error).__name__}: {text}"
    return {"tick": None, "where": blame(error), "message": message, "fix": ""}


class _Tally:
    """Passes everything on to an environment, and adds up what the first world pays."""

    def __init__(self, env: DenseEnv) -> None:
        self._env, self._open = env, True
        self.earned: dict[str, dict[str, float]] = {}
        self.spec, self.num_worlds, self.device = env.spec, env.num_worlds, env.device
        self.reset, self.close = env.reset, env.close

    def play_as(self, name: str) -> Mapping[str, Tensors]:
        assert isinstance(self._env, HasScripted)
        return self._env.play_as(name)

    def step(self, actions: Mapping[str, Tensors]) -> Any:
        step = self._env.step(actions)
        if self._open:
            for name, group in self.spec.groups.items():
                paid = cast("list[float]", step.outcome[name].reward_terms[0].sum(0).tolist())
                total = self.earned.setdefault(name, dict.fromkeys(group.reward_terms, 0.0))
                for term, value in zip(group.reward_terms, paid, strict=True):
                    total[term] += value
            self._open = not bool(step.world_ended[0])
        return step


def _player(
    name: str, within: Path, root: Path, settings: Mapping[str, Any], env: DenseEnv
) -> tuple[dict[str, ActorCritic], dict[str, Any]]:
    """The newest policy that still fits this world, or one that acts at random."""
    training = build(Training, presets.config(name, within))
    misfit = ""
    for run, _ in _trained(name, root):
        if not (checkpoint := run.latest()):
            continue
        made = build(Training, run.config)
        place = dataclasses.replace(made.environment, settings=dict(settings))
        wanted = dataclasses.replace(made, environment=place)
        try:
            misfit = unfit(run, checkpoint, wanted, within)
        except Damaged:
            continue
        if misfit:
            break  # the ones before it learned an even older version
        policies = make_policies(env.spec, made.ppo)
        policies.load_state_dict(checkpoint.load().policy)
        about = {"run": run.id, "name": run.name, "step": checkpoint.step, "misfit": ""}
        return policies_by_group(policies), about
    about = {"run": None, "name": "", "step": 0, "misfit": misfit}
    return policies_by_group(make_policies(env.spec, training.ppo)), about


def _trained(name: str, root: Path) -> list[tuple[Run, Status]]:
    """The Runs of this world that are over, newest first."""
    found: list[tuple[Run, Status]] = []
    for entry in entries(root):
        if entry.step and entry.status in (Status.FINISHED, Status.STOPPED):
            run = Run(root / entry.id)
            if run.config["environment"]["name"] == name:
                found.append((run, Status(entry.status)))
    return found


def saved_settings(name: str, within: Path) -> dict[str, Any]:
    """The settings of a world: those in its training.json, and otherwise the defaults."""
    given = presets.config(name, within)["environment"].get("settings", {})
    return complete(find(name, within), given)


def show(
    name: str, within: Path, root: Path, settings: Mapping[str, Any], replay: Path
) -> dict[str, Any]:
    """Play one episode of the world as it is now, into the file `replay`."""
    env = _Tally(make(name, 1, settings, within))
    try:
        policies, player = _player(name, within, root, settings, env)
        random = torch.Generator().manual_seed(0)
        if player["run"] and not has_rivals(env.spec):
            random = None
        source = scene_of(env._env)  # pyright: ignore[reportPrivateUsage]
        recording = None
        if source:
            source.watch([0])
            recording = Recording(replay, source.description, {"world": 0})

        def keep() -> None:
            nonlocal recording
            for _, frame in source.frames() if source else ():
                if recording:
                    recording.add(frame)
                    if frame.final:
                        recording.close()
                        recording = None

        try:
            seat = learned(env, policies, random)
            if env.spec.scripted and not player["run"]:
                # The strongest player that comes with the world shows more than acting at random.
                player["name"] = env.spec.scripted[-1]
                seat = scripted(env, player["name"])
            let_play(env, seat, seeds(0, "sample", 1), limit=TICKS, after_step=keep)
        finally:
            if recording:
                recording.close()
        return {
            "world": described(env.spec),
            "player": player,
            "earned": env.earned,
            "replay": replay.name if source else None,
        }
    finally:
        env.close()


def _stamp(folder: Path) -> list[tuple[str, int, int]]:
    """Changes whenever a file of the world does."""
    found: list[tuple[str, int, int]] = []
    for path in sorted(folder.rglob("*")):
        ours = path.suffix in (".py", ".json") and path.name != LOOKS
        if ours and "__pycache__" not in path.parts:
            try:
                about = path.stat()
            except FileNotFoundError:  # an editor is just replacing it
                continue
            found.append((path.name, about.st_mtime_ns, about.st_size))
    return found


def watch(name: str, within: Path, root: Path, out: Path) -> None:
    """Show the world again after every change, until standard input is closed.

    Each line of the input is a JSON object with settings to try instead of the saved ones.
    """
    sys.dont_write_bytecode = True  # a stale copy could hide an edit made within the same second
    folder, asked = within / name, "{}"
    began, looking_at, number = 0.0, _stamp(folder), 0

    def listen() -> None:
        nonlocal asked
        for line in sys.stdin:
            asked = line
        if not number:
            print(
                "wl preview ends when its input does. To see a world, use wl dev", file=sys.stderr
            )
        os._exit(0)

    def guard() -> None:
        """End the process if the world hangs and was edited since. Whoever started it can again."""
        while True:
            time.sleep(1)
            if began and time.monotonic() - began > 5 and _stamp(folder) != looking_at:
                os._exit(3)

    for work in (listen, guard):
        threading.Thread(target=work, daemon=True).start()
    out.mkdir(parents=True, exist_ok=True)
    shown: object = None
    newest, looked = "", 0.0
    while True:
        if time.monotonic() - looked > 2:
            looked = time.monotonic()
            newest = next((run.id for run, _ in _trained(name, root)), "")
        now = (_stamp(folder), asked, newest)
        if now == shown:
            time.sleep(0.1)
            continue
        looking_at, shown, number, began = now[0], now, number + 1, time.monotonic()
        state: dict[str, Any] = {"number": number, "asked": json.loads(asked), "problems": []}
        forget(name)
        # The process is in the name, so that a viewer never takes it for one from another time.
        replay = out / f"{number:06d}-{os.getpid()}.wlreplay"
        try:
            state["defaults"] = saved_settings(name, within)
            state["limits"] = limits(find(name, within))
            settings = complete(find(name, within), {**state["defaults"], **state["asked"]})
            state |= show(name, within, root, settings, replay)
            files.write_json(out / STATE, state | {"checked": False})
            tried = now[1]
            report = check(name, within, settings, lambda tried=tried: asked != tried)
            state["problems"] = problems(report)
            state["endings"] = report.seen.get("world endings", 0)
        except Outdated:
            continue
        except Exception as error:  # whatever is wrong with the world, its author should see it
            state["problems"] = [explain(error)]
        state["seconds"] = round(time.monotonic() - began, 2)
        files.write_json(out / STATE, state | {"checked": True})
        began = 0.0
        for old in out.glob("*.wlreplay"):
            if old.stem[:6] < f"{number - 2:06d}":
                old.unlink()
