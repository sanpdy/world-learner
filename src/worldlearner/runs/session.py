"""A world that goes on live while somebody watches it, and that they can change.

It writes a replay that never ends to its output, one frame at a time. Its input holds commands, a
JSON object on each line:

    {"do": "pause"} {"do": "go"} {"do": "tick"} {"do": "speed", "times": 4}
    {"do": "power", "name": "rain", "x": 3, "y": 4, "size": 2}

It ends when its input does.
"""

import dataclasses
import json
import os
import queue
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any

import torch

from worldlearner.core import DenseEnv, Playable, build, complete, find, make, seeds
from worldlearner.learn import Player, aimless, learned, make_policies, policies_by_group, scripted
from worldlearner.scene import Recording, SceneEvent, SceneFrame, scene_of

from . import presets
from .index import entries
from .launch import Training, unlike
from .record import Run

PICTURES = 30
"""How many frames to send in a second at most. Faster worlds leave some out."""


def host(
    name: str,
    within: Path,
    root: Path,
    *,
    by: str = "",
    settings: Mapping[str, Any] | None = None,
    seed: int = 0,
) -> None:
    """Let the world go on. `by` is the Checkpoint of the agents, as RUN@STEP."""
    commands: queue.Queue[dict[str, Any]] = queue.Queue()

    def listen() -> None:
        for line in sys.stdin:
            commands.put(json.loads(line))
        os._exit(0)

    threading.Thread(target=listen, daemon=True).start()
    # Whatever the world prints must not end up among the frames.
    out, sys.stdout = sys.stdout.buffer, sys.stderr
    env, player, who = _seat(name, within, root, by, settings or {}, seed)
    try:
        with torch.no_grad():
            _go_on(env, player, who, seed, out, commands)
    except BrokenPipeError:
        pass
    except Exception as error:
        sys.exit(f"{type(error).__name__}: {error}")
    finally:
        env.close()


def _seat(
    name: str, within: Path, root: Path, by: str, settings: Mapping[str, Any], seed: int
) -> tuple[DenseEnv, Player, dict[str, Any]]:
    """The world, who lives in it, and what to call them."""
    random = torch.Generator().manual_seed(seed)
    if not by:
        training = build(Training, presets.config(name, within))
        place = training.environment
        wanted = complete(find(place.name, within), {**place.settings, **settings})
        env = make(place.name, 1, wanted, within)
        if env.spec.scripted:
            best = env.spec.scripted[-1]
            return env, scripted(env, best), {"name": best, "run": None, "step": 0}
        blank = policies_by_group(make_policies(env.spec, training.ppo))
        return env, aimless(env, blank, random), {"name": "", "run": None, "step": 0}
    which, _, step = by.rpartition("@")
    if which not in {entry.id for entry in entries(root)}:
        raise LookupError(f"there is no Run {which}")
    run = Run(root / which)
    saved = {checkpoint.step: checkpoint for checkpoint in run.checkpoints()}
    if int(step) not in saved:
        raise LookupError(f"{run.name} has no intact Checkpoint {step}")
    training = build(Training, run.config)
    place = dataclasses.replace(
        training.environment, settings={**training.environment.settings, **settings}
    )
    env = make(place.name, 1, place.settings, run.code)
    if difference := unlike(run, env.spec):
        raise ValueError(f"{run.name} cannot live there: {difference}")
    policies = make_policies(env.spec, training.ppo)
    policies.load_state_dict(saved[int(step)].load().policy)
    policies.to(env.device)
    # One agent alone does its best. Many who all did what is most likely would all do the same.
    crowd = sum(group.slots for group in env.spec.groups.values()) > 1
    random = torch.Generator(env.device).manual_seed(seed)
    player = learned(env, policies_by_group(policies), random if crowd else None)
    return env, player, {"name": run.name, "run": run.id, "step": int(step)}


def _go_on(
    env: DenseEnv,
    player: Player,
    who: Mapping[str, Any],
    seed: int,
    out: IO[bytes],
    commands: "queue.Queue[dict[str, Any]]",
) -> None:
    source = scene_of(env)
    if source is None:
        raise LookupError(f"{env.spec.name} has no scene, so there is nothing to watch")
    powers = list[dict[str, Any]]()
    playable = env if isinstance(env, Playable) else None
    if playable:
        playable.endless()
        powers = [power._asdict() for power in playable.powers]
    about = {"player": dict(who), "powers": powers, "seed": seed}
    recording = Recording(out, source.description, about, together=1)
    source.watch([0])
    ready = env.reset(seeds(seed, "live", 1).to(env.device))
    missed: list[SceneEvent] = []
    before, sent = 0, 0.0
    """Ticks of the episodes that are over, and when the last frame was sent."""

    def show(frame: SceneFrame, always: bool = False) -> None:
        nonlocal sent, before, missed
        tick = before + frame.tick
        missed += [event._replace(tick=tick) for event in frame.events]
        now = time.monotonic()
        if always or frame.final or now - sent >= 1 / PICTURES:
            whole = dataclasses.replace(frame, tick=tick, events=tuple(missed), final=False)
            recording.add(whole)
            missed, sent = [], now
        if frame.final:
            before = tick + 1
            missed.append(SceneEvent(tick, "again", text="A new episode begins"))

    show(source.frames()[0][1], True)
    paused, times, due = False, 1.0, time.monotonic()
    while True:
        once = False
        while True:
            try:
                wait = None if paused and not once else max(0.0, due - time.monotonic())
                command = commands.get(timeout=wait) if wait != 0 else commands.get_nowait()
            except queue.Empty:
                break
            match command.get("do"):
                case "pause":
                    paused = True
                case "go":
                    paused, due = False, time.monotonic()
                case "tick":
                    once = True
                case "speed":
                    times = min(1000.0, max(0.05, float(command["times"])))
                    due = time.monotonic()
                case "power" if playable:
                    x, y, size = (float(command[part]) for part in ("x", "y", "size"))
                    playable.wield(str(command["name"]), 0, x, y, size)
                    once = paused  # so that it can be seen
                case other:
                    raise ValueError(f"nobody can {other}")
            if once:
                due = time.monotonic()
                if commands.empty():
                    break
        step = env.step(player(ready))
        ready = step.ready
        for _, frame in source.frames():
            show(frame, paused)
        # If it cannot keep up, it goes as fast as it can, and does not try to catch up later.
        due = max(time.monotonic() - 0.1, due + source.description.seconds_per_tick / times)
