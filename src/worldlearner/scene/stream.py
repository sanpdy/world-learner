"""Passing live frames to viewers without ever waiting for them."""

import threading
from collections import deque
from typing import NamedTuple

from .frame import SceneEvent, SceneFrame

KEPT_EVENTS = 1000


class Update(NamedTuple):
    frame: SceneFrame
    events: tuple[SceneEvent, ...]
    """What happened since the last update, also in frames that were skipped."""
    skipped: int


class Reader:
    """One viewer's place in a stream. It holds the newest frame only."""

    def __init__(self, stream: "Stream") -> None:
        self._stream = stream
        self._changed = threading.Condition()
        self._frame: SceneFrame | None = None
        self._events: deque[SceneEvent] = deque(maxlen=KEPT_EVENTS)
        self._skipped = 0
        self._closed = False

    def next(self, timeout: float | None = None) -> Update | None:
        """Wait for a frame that this reader has not seen. None if none came, or after `close`."""
        with self._changed:
            self._changed.wait_for(lambda: self._frame is not None or self._closed, timeout)
            if self._frame is None:
                return None
            update = Update(self._frame, tuple(self._events), self._skipped)
            self._frame, self._skipped = None, 0
            self._events.clear()
            return update

    def close(self) -> None:
        self._stream.remove(self)
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    def offer(self, frame: SceneFrame) -> None:
        with self._changed:
            self._skipped += self._frame is not None
            self._frame = frame
            self._events.extend(frame.events)
            self._changed.notify_all()


class Stream:
    """The frames of one world. Any number of viewers can come and go."""

    def __init__(self) -> None:
        self._readers: tuple[Reader, ...] = ()
        self._lock = threading.Lock()

    @property
    def watched(self) -> bool:
        return bool(self._readers)

    def subscribe(self) -> Reader:
        reader = Reader(self)
        with self._lock:
            self._readers = (*self._readers, reader)
        return reader

    def remove(self, reader: Reader) -> None:
        with self._lock:
            self._readers = tuple(r for r in self._readers if r is not reader)

    def publish(self, frame: SceneFrame) -> None:
        """Replace the frame that each reader has not fetched yet. Never waits for a reader."""
        for reader in self._readers:
            reader.offer(frame)
