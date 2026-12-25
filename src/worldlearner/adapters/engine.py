"""Worlds that run in another program, such as a game engine, on the same computer.

The program connects to a port of ours and then answers messages, one at a time. All numbers are
little-endian. A message is its length (u32, without these 4 bytes), one byte that says what it is,
and the rest. W is the number of worlds and S the number of agents (slots) in a group.

    from the program
    0 hello   JSON: protocol, token, about, frames_per_second, scene, renderer, renderer_is_cpu
    1 failed  why, as text
    2 state   after a reset: observations, frames
              after a step:  over u8[W], late u8[W], rewards f32[W, S, terms] of each group,
                             observations before any new episode, again after it if any world
                             has ended, frames
    to the program
    10 reset  watched, seeds i64[W]
    11 step   watched, each part of each action: i32[W, S], or f32[W, S, size]

    watched       u32 how many, and then i32 for each world whose scene is wanted
    observations  for each name of each group: f32[W, S, size]. Or for cameras one RGB picture with
                  ceil(sqrt(W * S)) small ones in a row
    frames        u32 how many, and then for each: i32 world, episode, tick, final, n, entity[n],
                  kind[n]; f32 position[n, 3], rotation[n, 4], numbers

All agents of a world are there from its beginning to its end, and act at every tick. `about` is
described in `godot/worldlearner.gd`.
"""

import atexit
import collections
import contextlib
import json
import math
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor

from worldlearner.core import (
    Continuous,
    Discrete,
    EnvSpec,
    Field,
    GroupSpec,
    Outcome,
    Ready,
    Step,
    Tensors,
)
from worldlearner.scene import SceneDescription, SceneFrame, SceneSource

PROTOCOL = 1
HELLO, FAILED, STATE, RESET, STEP = 0, 1, 2, 10, 11
_ADDON = Path(__file__).parent / "godot" / "worldlearner.gd"

type Array = np.ndarray[Any, Any]


class EngineError(RuntimeError):
    """The other program could not start, broke a rule or went away."""


def godot(
    worlds: int,
    game: Path,
    connection: str = "res://connection.gd",
    *,
    frames_per_second: int = 60,
    headless: bool = False,
    programs: int = 0,
) -> "EngineEnv":
    """Worlds from the Godot project in the folder `game`. Its script `connection` says what agents
    see, can do and earn: see `godot/worldlearner.gd`.

    Godot itself is the program in the environment variable GODOT, or `godot` on the PATH. With
    `headless` it opens no window and needs no graphics card, but then cameras do not work.

    The worlds are spread over several `programs`, which run at the same time. 0 picks a number
    that suits this computer.
    """
    program = os.environ.get("GODOT") or shutil.which("godot")
    if not program:
        raise EngineError("cannot find Godot. Put where it is in the environment variable GODOT")
    if not (game / "project.godot").is_file():
        raise EngineError(f"there is no Godot project in {game}")
    look = ["--headless"] if headless else ["--audio-driver", "Dummy", "--disable-vsync"]
    # A window is needed for cameras. This one is small and beside the screen.
    look += [] if headless else ["--windowed", "--resolution", "64x64", "--position", "-4000,-4000"]
    steps = ["--fixed-fps", str(frames_per_second), "--disable-render-loop"]
    command = [program, "--path", str(game), "--script", str(_ADDON), *look, *steps, "--"]
    env = EngineEnv(
        worlds,
        lambda port, share: [*command, str(port), str(share), connection],
        programs or min(max(worlds // 8, 1), 8, max((os.cpu_count() or 1) // 2, 1)),
    )
    if env.frames_per_second != frames_per_second:
        env.close()
        raise EngineError(
            f"the game runs its physics {env.frames_per_second} times a second. "
            f"Pass frames_per_second={env.frames_per_second}"
        )
    return env


class EngineEnv:
    """Worlds in the programs that `command(port, worlds)` starts."""

    def __init__(
        self,
        worlds: int,
        command: Callable[[int, int], list[str]],
        programs: int = 1,
        wait: float = 60,
    ) -> None:
        self.num_worlds, self.device = worlds, torch.device("cpu")
        if not 1 <= programs <= worlds:
            raise ValueError(f"{worlds} worlds cannot be spread over {programs} programs")
        shares = [worlds // programs + (n < worlds % programs) for n in range(programs)]
        self._programs = [_Program(share, command, wait) for share in shares]
        atexit.register(self.close)
        try:
            for program in self._programs:
                program.connect()
        except BaseException:
            self.close()
            raise
        first = self._programs[0]
        about = first.hello["about"]
        self.spec = _spec(about)
        self.frames_per_second = int(first.hello["frames_per_second"])
        self.renderer = str(first.hello["renderer"])
        self._cameras = {
            (group, name)
            for group, given in about["groups"].items()
            for name, field in given["observation"].items()
            if "cameras" in field
        }
        if self._cameras and first.hello["renderer_is_cpu"]:
            self.close()
            raise EngineError(f"{self.renderer} draws on the CPU. Cameras need a graphics card")
        shown = first.hello["scene"]
        self._scene = _EngineScene(SceneDescription.from_json(_plain(shown))) if shown else None

    def scene(self) -> SceneSource | None:
        return self._scene

    def reset(self, seeds: Tensor) -> Mapping[str, Ready]:
        self._ticks = np.zeros(self.num_worlds, np.int64)
        self._episode = np.zeros(self.num_worlds, np.int64)
        answers = self._ask(RESET, [seeds.cpu().numpy().astype("<i8")])
        seen = _together([self._observations(a) for a in answers])
        self._show(answers)
        return self._ready(seen, np.ones(self.num_worlds, np.bool_))

    def step(self, actions: Mapping[str, Tensors]) -> Step:
        sent: list[Array] = []
        for name, group in self.spec.groups.items():
            for part, space in group.action.items():
                kind = "<i4" if isinstance(space, Discrete) else "<f4"
                sent.append(actions[name][part].cpu().numpy().astype(kind))
        answers = self._ask(STEP, sent)
        overs: list[Array] = []
        lates: list[Array] = []
        rewards: dict[str, list[Array]] = {name: [] for name in self.spec.groups}
        befores: list[dict[str, dict[str, Tensor]]] = []
        afters: list[dict[str, dict[str, Tensor]]] = []
        for answer in answers:
            overs.append(answer.take("u1", (answer.worlds,)).astype(np.bool_))
            lates.append(answer.take("u1", (answer.worlds,)).astype(np.bool_))
            for name, group in self.spec.groups.items():
                shape = answer.worlds, group.slots, len(group.reward_terms)
                rewards[name].append(_finite(answer.take("<f4", shape), f"reward(): {name}"))
            befores.append(self._observations(answer))
            renewed = (overs[-1] | lates[-1]).any()
            afters.append(self._observations(answer) if renewed else befores[-1])
        self._show(answers)
        over, late = np.concatenate(overs), np.concatenate(lates)
        ended = over | late
        successor = _together(befores)
        now = _together(afters) if ended.any() else successor
        outcome: dict[str, Outcome] = {}
        for name, group in self.spec.groups.items():
            shape = self.num_worlds, group.slots
            terms = torch.from_numpy(np.concatenate(rewards[name]))
            outcome[name] = Outcome(
                torch.from_numpy(self._episode * group.slots)[:, None] + torch.arange(shape[1]),
                terms.sum(-1),
                terms,
                torch.from_numpy(over)[:, None].expand(shape),
                torch.from_numpy(late & ~over)[:, None].expand(shape),
                successor[name],
                torch.ones(shape, dtype=torch.bool),
            )
        self._ticks = np.where(ended, 0, self._ticks + 1)
        self._episode = self._episode + ended
        return Step(
            outcome,
            self._ready(now, ended),
            torch.from_numpy(ended),
            torch.zeros(self.num_worlds, dtype=torch.int64),
            torch.from_numpy(self._ticks),
        )

    def close(self) -> None:
        atexit.unregister(self.close)
        for program in self._programs:
            program.hang_up()
        for program in self._programs:
            program.end()

    def _ready(self, seen: Mapping[str, Tensors], first: Array) -> dict[str, Ready]:
        ready: dict[str, Ready] = {}
        for name, group in self.spec.groups.items():
            shape = self.num_worlds, group.slots
            here = torch.ones(shape, dtype=torch.bool)
            who = torch.from_numpy(self._episode * group.slots)[:, None] + torch.arange(shape[1])
            ready[name] = Ready(seen[name], here, who, torch.from_numpy(first)[:, None] & here)
        return ready

    def _observations(self, rest: "_Answer") -> dict[str, dict[str, Tensor]]:
        seen: dict[str, dict[str, Tensor]] = {}
        for name, group in self.spec.groups.items():
            seen[name] = {}
            for part, field in group.observation.items():
                shape = rest.worlds, group.slots, *field.shape
                if (name, part) in self._cameras:
                    _, high, wide = field.shape
                    cells = shape[0] * shape[1]
                    columns = math.ceil(math.sqrt(cells))
                    rows = math.ceil(cells / columns)
                    atlas = rest.take("u1", (rows, high, columns, wide, 3))
                    small = atlas.transpose(0, 2, 4, 1, 3).reshape(-1, 3, high, wide)[:cells]
                    seen[name][part] = torch.from_numpy(small.reshape(shape)).float() / 255
                else:
                    values = _finite(rest.take("<f4", shape), f"see(): {part} of {name}")
                    seen[name][part] = torch.from_numpy(values)
        return seen

    def _show(self, answers: Sequence["_Answer"]) -> None:
        frames: list[tuple[int, SceneFrame]] = []
        first = 0
        for answer in answers:
            if self._scene:
                frames += [(first + w, f) for w, f in answer.frames(self._scene.description)]
            else:
                answer.take("<u4", (1,))
            answer.finish()
            first += answer.worlds
        if self._scene:
            self._scene.now = sorted(frames, key=lambda shown: shown[0])

    def _ask(self, kind: int, parts: Sequence[Array]) -> list["_Answer"]:
        """Send every program its part of `parts`, and wait until all of them have answered."""
        watched = np.array(self._scene.watched if self._scene else [], np.int64)
        first = 0
        for program in self._programs:
            last = first + program.worlds
            here = watched[(watched >= first) & (watched < last)] - first
            head = np.array([len(here), *here], "<u4").tobytes()
            program.send(kind, head + b"".join(part[first:last].tobytes() for part in parts))
            first = last
        return [_Answer(program.worlds, program.hear(STATE)) for program in self._programs]


class _Program:
    """One running program, and the line to it."""

    def __init__(self, worlds: int, command: Callable[[int, int], list[str]], wait: float) -> None:
        self.worlds, self._wait = worlds, wait
        self.hello: Mapping[str, Any] = {}
        self._said: collections.deque[str] = collections.deque(maxlen=30)
        self._line: socket.socket | None = None
        self._token = secrets.token_hex(16)  # so that no other program can answer in its place
        self._door = socket.create_server(("127.0.0.1", 0))
        self._door.settimeout(0.2)
        self._process = subprocess.Popen(
            command(self._door.getsockname()[1], worlds),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=os.environ | {"WORLDLEARNER_TOKEN": self._token},
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        threading.Thread(target=self._listen, daemon=True).start()

    def connect(self) -> None:
        until = time.monotonic() + self._wait
        while self._line is None:
            with contextlib.suppress(TimeoutError):
                self._line, _ = self._door.accept()
            if self._line is None and self._process.poll() is not None:
                raise self._gone("the program ended before it connected")
            if time.monotonic() > until:
                raise self._gone(f"the program did not connect within {self._wait:.0f} s")
        self._door.close()
        self._line.settimeout(self._wait)
        self._line.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        hello = cast("dict[str, Any]", json.loads(bytes(self.hear(HELLO))))
        if hello["protocol"] != PROTOCOL:
            raise EngineError(f"the program speaks protocol {hello['protocol']}, not {PROTOCOL}")
        if not secrets.compare_digest(str(hello["token"]), self._token):
            raise EngineError("another program answered")
        self.hello = hello

    def send(self, kind: int, payload: bytes) -> None:
        if self._line is None:
            raise EngineError("this world is closed")
        try:
            self._line.sendall((len(payload) + 1).to_bytes(4, "little") + bytes([kind]) + payload)
        except OSError as error:
            raise self._gone("the program went away") from error

    def hear(self, expected: int) -> memoryview:
        message = self._read(int.from_bytes(self._read(4), "little"))
        if message[0] == FAILED:
            raise self._gone(bytes(message[1:]).decode(errors="replace"))
        if message[0] != expected:
            raise EngineError(f"the program sent a message {message[0]} instead of {expected}")
        return message[1:]

    def hang_up(self) -> None:
        """Then the program ends by itself."""
        self._door.close()
        if self._line:
            self._line.close()
            self._line = None

    def end(self) -> None:
        try:
            self._process.wait(5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def _listen(self) -> None:
        assert self._process.stdout is not None
        for line in self._process.stdout:
            self._said.append(line.rstrip())

    def _read(self, count: int) -> memoryview:
        assert self._line is not None
        whole = memoryview(bytearray(count))
        have = 0
        while have < count:
            try:
                got = self._line.recv_into(whole[have:])
            except TimeoutError as error:
                raise self._gone("the program does not answer") from error
            except OSError:
                got = 0
            if not got:
                raise self._gone("the program went away")
            have += got
        return whole

    def _gone(self, why: str) -> EngineError:
        time.sleep(0.2)  # for its last words
        said = "\n".join(f"  {line}" for line in self._said if line)
        return EngineError(f"{why}\nIt said:\n{said}" if said else why)


class _Answer:
    """The part of a message about a state that has not been read yet."""

    def __init__(self, worlds: int, data: memoryview) -> None:
        self.worlds, self._data = worlds, data

    def take(self, kind: str, shape: tuple[int, ...]) -> Array:
        dtype = np.dtype(kind)
        size = dtype.itemsize * math.prod(shape)
        if size > len(self._data):
            raise EngineError(f"a message is too short: {len(self._data)} bytes for {kind} {shape}")
        part, self._data = self._data[:size], self._data[size:]
        # A copy, since the numbers in a message can be at any address.
        return np.frombuffer(part, dtype).reshape(shape).astype(dtype.newbyteorder("="))

    def frames(self, about: SceneDescription) -> list[tuple[int, SceneFrame]]:
        frames: list[tuple[int, SceneFrame]] = []
        for _ in range(int(self.take("<u4", (1,))[0])):
            world, episode, tick, final, n = self.take("<i4", (5,)).tolist()
            frame = SceneFrame(
                episode,
                tick,
                entity=self.take("<i4", (n,)),
                kind=self.take("<i4", (n,)),
                position=self.take("<f4", (n, 3)),
                rotation=self.take("<f4", (n, 4)),
                values=np.zeros((n, about.width), np.float32),
                numbers=self.take("<f4", (len(about.numbers),)),
                final=bool(final),
            )
            frames.append((world, frame))
        return frames

    def finish(self) -> None:
        if len(self._data):
            raise EngineError(f"a message is too long by {len(self._data)} bytes")


class _EngineScene:
    def __init__(self, description: SceneDescription) -> None:
        self.description = description
        self.watched: list[int] = []
        self.now: list[tuple[int, SceneFrame]] = []

    def watch(self, worlds: Sequence[int]) -> None:
        self.watched = sorted(set(worlds))

    def frames(self) -> list[tuple[int, SceneFrame]]:
        return self.now


def _finite(values: Array, where: str) -> Array:
    if not np.isfinite(values).all():
        raise EngineError(f"{where} has a number that is not finite")
    return values


def _together(parts: Sequence[Mapping[str, Tensors]]) -> dict[str, dict[str, Tensor]]:
    """What the worlds of all programs see, one after the other."""
    return {
        group: {name: torch.cat([part[group][name] for part in parts]) for name in names}
        for group, names in parts[0].items()
    }


def _plain(value: Any) -> Any:
    """Whole numbers as such. JSON from Godot has none."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in cast("dict[str, Any]", value).items()}
    if isinstance(value, list):
        return [_plain(v) for v in cast("list[Any]", value)]
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _spec(about: Mapping[str, Any]) -> EnvSpec:
    groups: dict[str, GroupSpec] = {}
    for name, given in cast("dict[str, dict[str, Any]]", about["groups"]).items():
        seen: dict[str, Field] = {}
        for part, field in cast("dict[str, dict[str, Any]]", given["observation"]).items():
            if "cameras" in field:
                shape = 3, int(field["height"]), int(field["width"])
                seen[part] = Field(shape, low=0, high=1, meaning="red, green and blue")
            else:
                low, high = float(field.get("low", -math.inf)), float(field.get("high", math.inf))
                meaning = str(field.get("meaning", ""))
                seen[part] = Field((int(field["size"]),), low=low, high=high, meaning=meaning)
        action: dict[str, Discrete | Continuous] = {}
        for part, space in cast("dict[str, dict[str, Any]]", given["action"]).items():
            if "options" in space:
                action[part] = Discrete(tuple(space["options"]))
            else:
                low, high = float(space.get("low", -1)), float(space.get("high", 1))
                action[part] = Continuous(int(space["size"]), low, high)
        terms, rivals = tuple(given["reward_terms"]), str(given.get("rivals", ""))
        sides = tuple(int(side) for side in given.get("sides", ()))
        groups[name] = GroupSpec(int(given["slots"]), seen, action, terms, rivals, sides)
    return EnvSpec(str(about["name"]), groups, max_ticks=int(about["max_ticks"]))
