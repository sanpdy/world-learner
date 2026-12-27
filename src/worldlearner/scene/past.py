"""Remembering who was there: whose child they were, whom they married, and who led whom.

A frame knows only who is there now. This looks at one frame after the other, and notes what the
kinds with a `Past` want to be remembered. It is written into recordings bit by bit, and kept with
saved worlds, as JSON:

    fresh    true if a new episode begins, and all of before is forgotten
    bodies   [entity, kind, name, side, first tick, tick when it was gone or -1,
              [parents], [[tick, partner], ...], [[tick, leader], ...]], again if something changed
    sizes    [tick, [[entity, size], ...]], about once in a second
"""

import threading
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from .frame import NOBODY, Kind, SceneDescription, SceneFrame

REMEMBERED = 20_000
"""How many bodies to remember. After that, those who were gone first are forgotten."""
SAMPLES = 4_000
"""How many sizes to keep. After that, every second one is left out."""


class _Columns(NamedTuple):
    """Where the values are that matter for a kind, or -1."""

    names: tuple[int, ...]
    side: int
    parents: tuple[int, ...]
    partner: int
    leader: int
    size: int


class Memory:
    """What is remembered of one world. It may be saved while another thread adds to it."""

    def __init__(self, description: SceneDescription, before: Mapping[str, Any] | None = None):
        self._kinds = description.kinds
        self._columns = {k: _columns(kind) for k, kind in enumerate(description.kinds) if kind.past}
        self._every = max(1, round(1 / description.seconds_per_tick))
        self._lock = threading.Lock()
        self._episode: int | None = None
        self._next = 0
        """When to note the sizes again."""
        self._bodies: dict[int, list[Any]] = {}
        self._here: dict[int, tuple[float, ...]] = {}
        """What was seen last of those who are there, to notice changes."""
        self._sizes: list[list[Any]] = []
        self._new_bodies: dict[int, list[Any]] = {}
        self._new_sizes: list[list[Any]] = []
        self._fresh = False
        if before and self._columns:
            self._bodies = {body[0]: body for body in before["bodies"]}
            self._here = {e: () for e, body in self._bodies.items() if body[5] < 0}
            self._sizes = list(before["sizes"])
            if len(self._sizes) > 1:
                self._every = max(self._every, self._sizes[-1][0] - self._sizes[-2][0])
            self._next = self._sizes[-1][0] + self._every if self._sizes else 0

    def add(self, frame: SceneFrame) -> None:
        """Look at the next frame. The same one again changes nothing."""
        if self._columns:
            with self._lock:
                self._add(frame)

    def news(self) -> dict[str, Any]:
        """What is new since the last call, without what is empty."""
        with self._lock:
            found = {
                "fresh": self._fresh,
                "bodies": [_copy(body) for body in self._new_bodies.values()],
                "sizes": self._new_sizes,
            }
            self._new_bodies, self._new_sizes, self._fresh = {}, [], False
        return {name: value for name, value in found.items() if value}

    def keep(self) -> dict[str, Any]:
        """All of it, for `before`."""
        with self._lock:
            return {
                "bodies": [_copy(body) for body in self._bodies.values()],
                "sizes": list(self._sizes),
            }

    def _add(self, frame: SceneFrame) -> None:
        if self._episode not in (None, frame.episode):
            self._bodies, self._here, self._sizes, self._next = {}, {}, [], 0
            self._new_bodies, self._new_sizes, self._fresh = {}, [], True
        self._episode = frame.episode
        there: set[int] = set()
        sizes: list[list[Any]] = []
        for k, columns in self._columns.items():
            rows = np.flatnonzero(frame.kind == k)
            wanted = [*columns.names, columns.side, columns.partner, columns.leader]
            table = frame.values[np.ix_(rows, [max(0, column) for column in wanted])]
            seen: list[list[float]] = table.tolist()
            entities: list[int] = frame.entity[rows].tolist()
            there.update(entities)
            for row, entity, values in zip(rows.tolist(), entities, seen, strict=True):
                now = tuple(values)
                if self._here.get(entity) != now:
                    self._here[entity] = now
                    if self._note(frame, k, columns, row, entity):
                        self._new_bodies[entity] = self._bodies[entity]
            if columns.size >= 0:
                counts = frame.values[rows, columns.size].tolist()
                sizes += [[e, round(c, 2)] for e, c in zip(entities, counts, strict=True)]
        for entity in [one for one in self._here if one not in there]:
            del self._here[entity]
            self._bodies[entity][5] = frame.tick
            self._new_bodies[entity] = self._bodies[entity]
        if sizes and frame.tick >= self._next:
            self._sizes.append([frame.tick, sizes])
            self._next = frame.tick + self._every
            self._new_sizes.append(self._sizes[-1])
        self._forget()

    def _note(self, frame: SceneFrame, k: int, columns: _Columns, row: int, entity: int) -> bool:
        """Note what is known about one body, and say whether anything is new."""
        kind, values = self._kinds[k], frame.values[row]

        def other(column: int) -> int:
            return int(values[column]) if column >= 0 else NOBODY

        body = self._bodies.get(entity)
        was = _copy(body) if body else None
        if body is None:
            parents = [one for one in map(other, columns.parents) if one >= 0]
            body = self._bodies[entity] = [entity, k, "", 0, frame.tick, -1, parents, [], []]
        said = [kind.values[c].options[int(values[c])] for c in columns.names]
        body[2] = " ".join(said) or kind.name
        body[3], body[5] = max(0, other(columns.side)), -1
        for place, column in ((7, columns.partner), (8, columns.leader)):
            who = other(column)
            if who >= 0 and (not body[place] or body[place][-1][1] != who):
                body[place].append([frame.tick, who])
        return body != was

    def _forget(self) -> None:
        if len(self._bodies) > REMEMBERED:
            gone = sorted((b for b in self._bodies.values() if b[5] >= 0), key=lambda b: b[5])
            for body in gone[: REMEMBERED // 10]:
                del self._bodies[body[0]]
        if len(self._sizes) > SAMPLES:
            del self._sizes[1::2]
            self._every *= 2


def _copy(body: list[Any]) -> list[Any]:
    """As it is now, with lists of its own."""
    return [*body[:6], *map(list, body[6:])]


def _columns(kind: Kind) -> _Columns:
    assert kind.past
    place = {value.name: i for i, value in enumerate(kind.values)}
    return _Columns(
        tuple(place[n] for n in ("name", "family") if n in place and kind.values[place[n]].options),
        place.get(kind.side, -1),
        tuple(place[name] for name in kind.past.parents),
        place.get(kind.past.partner, -1),
        place.get(kind.past.leader, -1),
        place.get(kind.past.size, -1),
    )
