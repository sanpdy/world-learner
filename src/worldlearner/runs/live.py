"""Showing one of the worlds that a Run learns in, while somebody is watching.

A viewer asks again and again, and says how far it has come. The training process looks for that
between two updates. It then draws one world for a while, in short pieces that follow on from
each other, and the viewer plays them one after the other. Nothing is drawn, and nothing gets
slower, while nobody asks or while enough pieces are waiting.
"""

import contextlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from worldlearner.core import Step
from worldlearner.scene import Recording, SceneFrame, SceneSource

from . import files

FOLDER, ASKED = files.PARTIAL + "live", files.PARTIAL + "watched"
PIECES = "[0-9]*.wlreplay"
"""Only the finished ones, which can be read."""
PIECE, TAKE = 1.0, 30.0
"""Seconds of simulated time in a piece, and in one world before it is another one's turn."""
PATIENCE = 6.0
"""For how long somebody who asked is still there, in seconds."""
AHEAD, KEPT = 4, 24
"""Pieces to have ready for a viewer, and to keep."""


def ask(folder: Path, after: int) -> list[dict[str, Any]]:
    """The pieces after number `after`, for a viewer of the Run in `folder`."""
    mark = folder / ASKED
    with contextlib.suppress(PermissionError):  # being read right now. The next time will do
        mark.write_text(json.dumps({"after": after}), encoding="utf-8")
    found: list[dict[str, Any]] = []
    for path in sorted((folder / FOLDER).glob(PIECES)):
        number, step, world = path.stem.split("-")
        if int(number) > after:
            about = {"number": int(number), "step": int(step), "world": int(world)}
            found.append({"name": path.name, **about})
    return found


def piece(folder: Path, name: str) -> Path:
    for path in (folder / FOLDER).glob(PIECES):
        if path.name == name:
            return path
    raise LookupError(f"there is no piece {name}")


class Live:
    """The side of the training process."""

    def __init__(self, folder: Path, source: SceneSource | None) -> None:
        self._folder, self._source = folder, source
        self._step = self._number = 0
        self._world: int | None = None
        self._wanted = False
        self._waiting_since = 0.0
        self._recording: Recording | None = None
        self._first = self._begun = 0
        self._name = ""
        self._last: SceneFrame | None = None
        self.close()
        if source:
            tick = source.description.seconds_per_tick
            self._piece, self._take = max(1, round(PIECE / tick)), max(1, round(TAKE / tick))

    def before_update(self, step: int) -> None:
        """See whether anybody is watching. `step` is how much was learned until now."""
        self._step = step
        if self._source is None:
            return
        after = self._asked()
        wanted = after is not None and after + AHEAD >= self._number
        if wanted and not self._wanted:
            self._waiting_since = time.monotonic()
        self._wanted = wanted
        if after is None:
            self._leave()

    def after_step(self, step: Step) -> None:
        if self._source is None or not (self._wanted or self._world is not None):
            return
        if self._world is None:
            # Best from the beginning of an episode, if one begins soon.
            begun = step.world_ended.nonzero()
            if len(begun):
                self._watch(int(begun[0, 0]))
            elif time.monotonic() - self._waiting_since > 1:
                self._watch(0)
            return
        for _, frame in self._source.frames():
            self._keep(frame)
            if frame.final or frame.tick - self._begun >= self._take:
                self._leave()
                self._waiting_since = time.monotonic()
                return  # what comes after the end is another episode

    def close(self) -> None:
        self._leave()
        shutil.rmtree(self._folder / FOLDER, ignore_errors=True)
        with contextlib.suppress(OSError):
            (self._folder / ASKED).unlink()

    def _asked(self) -> int | None:
        """How far a viewer has come, or None without one."""
        mark = self._folder / ASKED
        try:
            if time.time() - mark.stat().st_mtime > PATIENCE:
                return None
            return int(json.loads(mark.read_text(encoding="utf-8"))["after"])
        except FileNotFoundError:
            return None
        except (ValueError, PermissionError):  # being written right now
            return self._number if self._wanted else None

    def _watch(self, world: int) -> None:
        assert self._source is not None
        self._world, self._last, self._begun = world, None, -1
        self._source.watch([world])

    def _leave(self) -> None:
        self._finish()
        if self._world is not None and self._source:
            self._source.watch([])
        self._world = self._last = None

    def _keep(self, frame: SceneFrame) -> None:
        assert self._source is not None
        if self._begun < 0:
            self._begun = frame.tick
        if self._recording is None:
            folder = self._folder / FOLDER
            folder.mkdir(exist_ok=True)
            self._name = f"{self._number:06d}-{self._step:012d}-{self._world:06d}.wlreplay"
            self._number += 1
            self._recording = Recording(
                folder / (files.PARTIAL + self._name), self._source.description
            )
            if self._last:  # so that one piece goes over into the next
                self._recording.add(self._last)
            self._first = frame.tick
        self._recording.add(frame)
        self._last = frame
        if frame.final or frame.tick - self._first + 1 >= self._piece:
            self._finish()

    def _finish(self) -> None:
        if self._recording is None:
            return
        self._recording.close()
        self._recording = None
        folder = self._folder / FOLDER
        (folder / (files.PARTIAL + self._name)).replace(folder / self._name)
        for old in sorted(folder.glob(PIECES))[:-KEPT]:
            with contextlib.suppress(OSError):  # somebody is still reading it, on Windows
                old.unlink()
