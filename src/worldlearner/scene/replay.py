"""Recording one episode of a scene to a file, and reading it without the simulator.

The file starts with MAGIC and the format version as an unsigned 32-bit number. Blocks follow. Each
has a header (see `_BLOCK`) and a body compressed with zlib. The first block is JSON: the
description of the scene, and `about`. Every other block holds up to FRAMES_PER_BLOCK frames:

    the length of the JSON as an unsigned 32-bit number
    JSON, padded with spaces to a multiple of 4 bytes:
        frames: [tick, number of entities, 1 if final] for each frame
        events: [index of the frame, name, who, other, text] for each event, and true after that
            if it is a small one
        past: what is new to remember in these frames, as in past.py. Left out if there is nothing
    then each array for all frames together: entity, kind, position, rotation, values, numbers

If the scene has layers, their cells follow, with one byte each. Every frame after the first one in
the block holds only what changed: the exclusive or with the frame before it. Files with layers have
version 2, and all others version 1.

All other numbers are little-endian and 4 bytes long. A file that was cut short can be read up to
the last whole block. Reading one never runs code from it.
"""

import json
import struct
import zlib
from bisect import bisect_right
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import TracebackType
from typing import IO, Any, NamedTuple, Self

import numpy as np

from .frame import SceneDescription, SceneEvent, SceneFrame
from .past import Memory

VERSION = 2
MAGIC = b"WLREPLAY"
FRAMES_PER_BLOCK = 64
LARGEST_BLOCK = 2**28
"""Unpacked, in bytes. A small file from somebody else could otherwise fill the memory."""

_BLOCK = struct.Struct("<4sIIqI")  # kind, bytes that follow, their CRC-32, first tick, frames
_COLUMNS = ("entity", "kind", "position", "rotation", "values", "numbers")


class BadReplay(Exception):
    """The file is not a replay, is damaged, or was written by a newer version."""


class Recording:
    """Writes one episode. It can be read once it is closed, or as it comes if it is sent."""

    def __init__(
        self,
        to: Path | IO[bytes],
        description: SceneDescription,
        about: Mapping[str, Any] | None = None,
        *,
        together: int = FRAMES_PER_BLOCK,
        memory: Memory | None = None,
    ) -> None:
        """`about` is any JSON object, such as which policy was playing.

        `together` frames wait for each other. Fewer arrive sooner, but take more space. A
        `memory` already knows who was there before.
        """
        self._together = together
        self._memory = memory or Memory(description)
        self.description = description
        self._waiting: list[SceneFrame] = []
        self._last_tick: int | None = None
        head = json.dumps(
            {"scene": description.to_json(), "about": dict(about or {})}, allow_nan=False
        )
        self._file: IO[bytes] = to.open("wb") if isinstance(to, Path) else to
        self._file.write(MAGIC + struct.pack("<I", 2 if description.layers else 1))
        self._block(b"HEAD", head.encode(), 0, 0)

    def add(self, frame: SceneFrame) -> None:
        """Add the next frame. Ticks may be left out, but not go back."""
        frame.check(self.description)
        if self._last_tick is not None and frame.tick <= self._last_tick:
            raise ValueError(f"tick {frame.tick} comes after tick {self._last_tick}")
        self._last_tick = frame.tick
        self._waiting.append(frame)
        self._memory.add(frame)
        if len(self._waiting) >= self._together or frame.final:
            self._write()

    def _write(self) -> None:
        frames, self._waiting = self._waiting, []
        if not frames:
            return
        news = self._memory.news()
        head = json.dumps(
            {
                "frames": [[f.tick, len(f.entity), int(f.final)] for f in frames],
                "events": [
                    [i, *(event[1:] if event.small else event[1:-1])]
                    for i, f in enumerate(frames)
                    for event in f.events
                ],
                **({"past": news} if news else {}),
            }
        ).encode()
        head += b" " * (-len(head) % 4)
        body = [struct.pack("<I", len(head)), head]
        for name in _COLUMNS:
            # Joined end to end, so `numbers` is one row after another as well.
            column = np.concatenate([getattr(f, name) for f in frames])
            body.append(column.astype(column.dtype.newbyteorder("<")).tobytes())
        if self.description.layers:
            cells = np.stack([f.cells for f in frames])
            cells[1:] ^= cells[:-1].copy()
            body.append(cells.tobytes())
        self._block(b"TICK", b"".join(body), frames[0].tick, len(frames))

    def _block(self, kind: bytes, body: bytes, tick: int, frames: int) -> None:
        packed = zlib.compress(body)
        self._file.write(_BLOCK.pack(kind, len(packed), zlib.crc32(packed), tick, frames) + packed)
        if self._together < FRAMES_PER_BLOCK:
            self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._write()
            self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, _: TracebackType | None
    ) -> None:
        self.close()


class _Place(NamedTuple):
    offset: int
    size: int
    checksum: int


class Replay:
    """Reads a recording. Frames are loaded as they are asked for."""

    def __init__(self, path: Path) -> None:
        self._file: IO[bytes] = path.open("rb")
        self._places: list[_Place] = []
        self._first_ticks: list[int] = []
        self._loaded: tuple[int, list[SceneFrame]] | None = None
        try:
            self._open(path.name)
        except (KeyError, TypeError, ValueError, struct.error) as error:
            self.close()
            raise BadReplay(f"{path.name} cannot be read: {error}") from error
        except BaseException:
            self.close()
            raise

    def _open(self, name: str) -> None:
        if self._file.read(len(MAGIC)) != MAGIC:
            raise BadReplay(f"{name} is not a replay")
        (version,) = struct.unpack("<I", self._file.read(4))
        if not 1 <= version <= VERSION:
            raise BadReplay(f"{name} has format {version}, and this version reads {VERSION}")
        end = self._file.seek(0, 2)
        offset, head = len(MAGIC) + 4, None
        while offset + _BLOCK.size <= end:
            self._file.seek(offset)
            kind, size, checksum, tick, _ = _BLOCK.unpack(self._file.read(_BLOCK.size))
            place = _Place(offset + _BLOCK.size, size, checksum)
            offset = place.offset + size
            if offset > end:
                break
            if kind == b"HEAD":
                head = json.loads(self._body(place))
            elif kind == b"TICK":
                self._places.append(place)
                self._first_ticks.append(tick)
        if head is None or not self._places:
            raise BadReplay(f"{name} holds no frames")
        self.description = SceneDescription.from_json(head["scene"])
        self.about: dict[str, Any] = head["about"]
        last = self._block(len(self._places) - 1)[-1]
        self.first_tick, self.last_tick = self._first_ticks[0], last.tick
        self.complete = last.final
        """Whether the recording goes on until the episode ended."""

    def at(self, tick: int) -> SceneFrame:
        """The world as it was at `tick`: the last frame that is not later."""
        if tick < self.first_tick:
            raise IndexError(f"the recording starts at tick {self.first_tick}")
        frames = self._block(bisect_right(self._first_ticks, tick) - 1)
        return frames[bisect_right(frames, tick, key=lambda frame: frame.tick) - 1]

    def __iter__(self) -> Iterator[SceneFrame]:
        for index in range(len(self._places)):
            yield from self._block(index)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _body(self, place: _Place) -> bytes:
        self._file.seek(place.offset)
        packed = self._file.read(place.size)
        if zlib.crc32(packed) != place.checksum:
            raise BadReplay("a part of the recording is damaged")
        unpack = zlib.decompressobj()
        body = unpack.decompress(packed, LARGEST_BLOCK)
        if not unpack.eof:
            raise BadReplay("a part of the recording is too large")
        return body

    def _block(self, index: int) -> list[SceneFrame]:
        if self._loaded is None or self._loaded[0] != index:
            try:
                frames = self._unpacked(self._body(self._places[index]))
            except (KeyError, TypeError, ValueError, IndexError, struct.error) as error:
                raise BadReplay(f"a part of the recording cannot be read: {error}") from error
            self._loaded = index, frames
        return self._loaded[1]

    def _unpacked(self, body: bytes) -> list[SceneFrame]:
        (length,) = struct.unpack_from("<I", body)
        head = json.loads(body[4 : 4 + length])
        counts = [count for _, count, _ in head["frames"]]
        total, scene, offset = sum(counts), self.description, 4 + length
        columns: dict[str, list[Any]] = {}
        for name, kind, width in (
            ("entity", "<i4", ()),
            ("kind", "<i4", ()),
            ("position", "<f4", (3,)),
            ("rotation", "<f4", (4,)),
            ("values", "<f4", (scene.width,)),
            ("numbers", "<f4", (len(scene.numbers),)),
        ):
            rows = len(counts) if name == "numbers" else total
            shape = (rows, *width)
            column = np.frombuffer(body, kind, int(np.prod(shape)), offset).reshape(shape)
            offset += column.nbytes
            ends = np.arange(1, rows) if name == "numbers" else np.cumsum(counts)[:-1]
            columns[name] = np.split(column, ends)
        changes = np.frombuffer(body, np.uint8, len(counts) * scene.squares, offset)
        cells = np.bitwise_xor.accumulate(changes.reshape(len(counts), scene.squares), 0)
        events: list[list[SceneEvent]] = [[] for _ in counts]
        for index, *event in head["events"]:
            events[index].append(SceneEvent(head["frames"][index][0], *event))
        return [
            SceneFrame(
                episode=0,
                tick=tick,
                **{name: columns[name][i] for name in _COLUMNS[:-1]},
                numbers=columns["numbers"][i][0],
                events=tuple(events[i]),
                final=bool(final),
                cells=cells[i],
            )
            for i, (tick, _, final) in enumerate(head["frames"])
        ]
