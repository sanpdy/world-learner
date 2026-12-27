"""A world that goes on live while somebody watches it, and that they can change.

It writes a replay that never ends to its output, one frame at a time. Its input holds commands, a
JSON object on each line:

    {"do": "pause"} {"do": "go"} {"do": "tick"} {"do": "speed", "times": 4}
    {"do": "power", "name": "rain", "x": 3, "y": 4, "size": 2}
    {"do": "picture", "data": "data:image/jpeg;base64,..."} {"do": "save", "id": "..."}

It ends when its input does. If it went on for a while, it is saved then as well.
"""

import dataclasses
import json
import os
import queue
import secrets
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any, NamedTuple

import torch

from worldlearner.core import (
    DenseEnv,
    Lasting,
    Playable,
    build,
    complete,
    find,
    make,
    seeds,
)
from worldlearner.learn import Player, aimless, learned, make_policies, policies_by_group, scripted
from worldlearner.scene import Memory, Recording, SceneEvent, SceneFrame, scene_of

from . import presets, saves
from .index import entries
from .launch import Training, unlike
from .record import Run

PICTURES = 30
"""How many frames to send in a second at most. Faster worlds leave some out."""
WORTH_KEEPING = 10.0
"""A world is saved when it is left after this many seconds of its own time, or a change to it."""
REMEMBERED = 20_000
"""How many sentences about what happened to keep."""


class Seat(NamedTuple):
    """A world, who lives in it, and all that is needed to make it again."""

    env: DenseEnv
    player: Player
    random: torch.Generator
    about: dict[str, Any]
    """`world`, `by`, `settings`, `seed`, and what to call the `player`."""
    code: dict[str, bytes]


def host(
    name: str,
    within: Path,
    root: Path,
    *,
    by: str = "",
    settings: Mapping[str, Any] | None = None,
    seed: int = 0,
    saved: str = "",
) -> None:
    """Let the world go on. `by` is the Checkpoint of the agents, as RUN@STEP.

    `saved` names a saved world to go on with. It knows all the rest itself.
    """
    commands: queue.Queue[dict[str, Any]] = queue.Queue()
    lives: list[_Life] = []

    def listen() -> None:
        for line in sys.stdin:
            commands.put(json.loads(line))
        for life in lives:
            life.leave()
        os._exit(0)

    threading.Thread(target=listen, daemon=True).start()
    # Whatever the world prints must not end up among the frames.
    out, sys.stdout = sys.stdout.buffer, sys.stderr
    before = saves.load(root, saved) if saved else None
    if before:
        about = before.about
        place = within if about["by"] else before.source
        seat = _seat(about["world"], place, root, about["by"], about["settings"], about["seed"])
    else:
        seat = _seat(name, within, root, by, settings or {}, seed)
    try:
        with torch.no_grad():
            life = _Life(seat, root, out, before)
            lives.append(life)
            life.go_on(commands)
    except BrokenPipeError:
        for life in lives:
            life.leave()
    except Exception as error:
        sys.exit(f"{type(error).__name__}: {error}")
    finally:
        seat.env.close()


def _seat(
    name: str, within: Path, root: Path, by: str, settings: Mapping[str, Any], seed: int
) -> Seat:
    random = torch.Generator().manual_seed(seed)
    about: dict[str, Any] = {"world": name, "by": by, "seed": seed}
    if not by:
        training = build(Training, presets.config(name, within))
        place = training.environment
        code = saves.read_code(within / name) if presets.is_world(name, within) else {}
        wanted = complete(find(place.name, within), {**place.settings, **settings})
        env = make(place.name, 1, wanted, within)
        about |= {"settings": wanted, "player": {"name": "", "run": None, "step": 0}}
        if env.spec.scripted:
            about["player"]["name"] = best = env.spec.scripted[-1]
            return Seat(env, scripted(env, best), random, about, code)
        blank = policies_by_group(make_policies(env.spec, training.ppo))
        return Seat(env, aimless(env, blank, random), random, about, code)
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
    called = {"name": run.name, "run": run.id, "step": int(step)}
    about |= {"world": place.name, "settings": dict(place.settings), "player": called}
    return Seat(env, player, random, about, {})


class _Life:
    """One world as it goes on."""

    def __init__(
        self, seat: Seat, root: Path, out: IO[bytes], before: saves.SavedWorld | None
    ) -> None:
        env, source = seat.env, scene_of(seat.env)
        if source is None:
            raise LookupError(f"{env.spec.name} has no scene, so there is nothing to watch")
        self._seat, self._root, self._source = seat, root, source
        self._playable = env if isinstance(env, Playable) else None
        self._lasting = env if isinstance(env, Lasting) else None
        if self._playable:
            self._playable.endless()
        self._moving = threading.Lock()
        """Held while the world changes, so that nobody saves half of a tick."""
        self._history: deque[SceneEvent] = deque(maxlen=REMEMBERED)
        self._life = secrets.token_hex(6)
        self._picture = ""
        self._offset = self._tick = 0
        """Ticks of the episodes that are over, and all ticks until now."""
        if before:
            self._life, self._picture = before.about["life"], before.about["picture"]
            self._offset, self._tick = before.about["offset"], before.about["tick"]
            self._history.extend(SceneEvent(*event) for event in before.history)
        self._began = self._saved_at = self._tick
        self._changed = self._left = False
        self._memory = Memory(source.description, before.past if before else None)
        powers = self._playable.powers if self._playable else ()
        self._recording = Recording(
            out,
            source.description,
            {
                "player": seat.about["player"],
                "powers": [power._asdict() for power in powers],
                "seed": seat.about["seed"],
                "lasting": self._lasting is not None,
                "history": [list(event) for event in self._history],
                "past": self._memory.keep(),
            },
            together=1,
            memory=self._memory,
        )
        source.watch([0])
        if before:
            if self._lasting is None:
                raise ValueError(f"{env.spec.name} cannot go on from where it was")
            self._ready = self._lasting.go_on(_part(before.state, "world."))
            seat.random.set_state(before.state["random"])
        else:
            start = seeds(seat.about["seed"], "live", 1)
            self._ready = env.reset(start.to(env.device))
        self._missed: list[SceneEvent] = []
        self._sent = 0.0
        """When the last frame was sent."""
        self._count(source.frames()[0][1])

    def go_on(self, commands: "queue.Queue[dict[str, Any]]") -> None:
        self._show(self._source.frames()[0][1], True)
        paused, times, due = False, 1.0, time.monotonic()
        pace = self._source.description.seconds_per_tick
        while True:
            once = used = False
            wanted: list[str] = []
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
                    case "power" if self._playable:
                        x, y, size = (float(command[part]) for part in ("x", "y", "size"))
                        self._playable.wield(str(command["name"]), 0, x, y, size)
                        used = self._changed = True
                        once = paused  # so that it can be seen
                    case "picture":
                        self._picture = str(command["data"])
                    case "save" if used:  # what was done takes effect with the next tick
                        wanted.append(str(command["id"]))
                    case "save":
                        self._save_or_say(str(command["id"]))
                    case other:
                        raise ValueError(f"nobody can {other}")
                if once:
                    due = time.monotonic()
                    if commands.empty():
                        break
            with self._moving:
                step = self._seat.env.step(self._seat.player(self._ready))
                self._ready = step.ready
                frames = [self._told(frame) for _, frame in self._source.frames()]
            for frame in frames:
                self._show(frame, paused)
            for name in wanted:
                self._save_or_say(name)
            # If it cannot keep up, it goes as fast as it can, and does not try to catch up later.
            due = max(time.monotonic() - 0.1, due + pace / times)

    def _count(self, frame: SceneFrame) -> None:
        """Note how many agents of each group are there."""
        kinds = [kind.name for kind in self._source.description.kinds]
        groups = self._seat.env.spec.groups
        self._there = {name: int((frame.kind == kinds.index(name)).sum()) for name in groups}

    def _told(self, frame: SceneFrame) -> SceneFrame:
        """The frame with ticks that count all episodes, after its events became history."""
        self._tick = tick = self._offset + frame.tick
        events = [event._replace(tick=tick) for event in frame.events]
        if frame.final:
            self._offset = tick + 1
            events.append(SceneEvent(tick, "again", text="A new episode begins"))
        self._history.extend(event for event in events if event.text)
        self._count(frame)
        told = dataclasses.replace(frame, tick=tick, events=tuple(events))
        self._memory.add(told)  # also if nobody sees it
        return told

    def _show(self, frame: SceneFrame, always: bool = False) -> None:
        if frame.tick < self._tick:  # it goes on in an episode that is not its first
            frame = dataclasses.replace(frame, tick=self._tick)
        self._missed += frame.events
        now = time.monotonic()
        if always or frame.final or now - self._sent >= 1 / PICTURES:
            whole = dataclasses.replace(frame, events=tuple(self._missed), final=False)
            self._recording.add(whole)
            self._missed, self._sent = [], now

    def _save_or_say(self, name: str) -> None:
        """Save it. If that fails, the world goes on, and says why."""
        try:
            with self._moving:
                self._save(name, left=False)
        except (OSError, LookupError) as error:
            text = f"The world could not be saved: {error}"
            self._missed.append(SceneEvent(self._tick, "trouble", text=text))

    def _save(self, name: str, *, left: bool) -> None:
        env = self._seat.env
        if self._lasting is None:
            raise LookupError(f"{env.spec.name} has no way to keep what it remembers")
        state = {f"world.{part}": value for part, value in self._lasting.keep().items()}
        state["random"] = self._seat.random.get_state()
        about = {
            **self._seat.about,
            "left": left,
            "life": self._life,
            "offset": self._offset,
            "tick": self._tick,
            "seconds": self._tick * self._source.description.seconds_per_tick,
            "there": self._there,
            "picture": self._picture,
        }
        past = self._memory.keep()
        saves.write(self._root, name, about, self._history, state, self._seat.code, past)
        self._saved_at, self._changed = self._tick, False

    def leave(self) -> None:
        """Save it for whoever comes back, unless hardly anything happened."""
        if not self._moving.acquire(timeout=8):
            return
        try:
            lived = self._tick - self._began
            enough = lived * self._source.description.seconds_per_tick >= WORTH_KEEPING
            new = self._tick != self._saved_at and (enough or self._changed)
            if self._lasting and new and not self._left:
                name = saves.new_id(self._seat.about["world"])
                self._save(name, left=True)
                saves.tidy(self._root, name)
        except Exception as error:  # nobody is left who could do something about it
            print(f"{type(error).__name__}: {error}", file=sys.stderr)
        finally:
            self._left = True
            self._moving.release()


def _part(state: Mapping[str, torch.Tensor], start: str) -> dict[str, torch.Tensor]:
    return {k.removeprefix(start): v for k, v in state.items() if k.startswith(start)}
