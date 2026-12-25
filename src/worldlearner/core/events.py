"""The contract for worlds where agents act at different times, are born, die, or answer late."""

import dataclasses
from collections.abc import Sequence
from typing import Any, Literal, Protocol

from .spec import EnvSpec, Tensors


@dataclasses.dataclass(frozen=True)
class Decision:
    """A request for one agent to act. It ends in exactly one Resolution."""

    request: int
    world: int
    group: str
    occupant: int
    time: float
    deadline: float | None
    """Simulated time after which the world stops waiting. None if it waits for ever."""
    observation: Any
    """Named tensors, or text and other values that do not fit in one."""
    allowed: Tensors | None = None
    """For discrete parts, which options were legal when it was asked: `[options]`."""


@dataclasses.dataclass(frozen=True)
class Reply:
    request: int
    action: Tensors


@dataclasses.dataclass(frozen=True)
class Resolution:
    """How a request ended: its action was used, was not legal, or never came in time."""

    request: int
    status: Literal["applied", "rejected", "cancelled"]
    time: float
    reason: str = ""


@dataclasses.dataclass(frozen=True)
class Refusal:
    """A reply that was ignored because its request had already ended, or never existed."""

    request: int
    reason: str


@dataclasses.dataclass(frozen=True)
class Result:
    """What an agent earned since its last Result. It does not need a new Decision."""

    world: int
    group: str
    occupant: int
    reward: float
    elapsed: float
    ending: Literal["terminated", "truncated"] | None = None


@dataclasses.dataclass(frozen=True)
class Life:
    world: int
    group: str
    occupant: int
    time: float


@dataclasses.dataclass(frozen=True)
class Events:
    time: float
    decisions: Sequence[Decision] = ()
    resolutions: Sequence[Resolution] = ()
    refusals: Sequence[Refusal] = ()
    results: Sequence[Result] = ()
    born: Sequence[Life] = ()
    exited: Sequence[Life] = ()


class EventEnv(Protocol):
    @property
    def spec(self) -> EnvSpec: ...
    def reset(self, seeds: Sequence[int]) -> Events: ...
    def advance(self, replies: Sequence[Reply], until: float) -> Events:
        """Deliver replies, then run until `until` or until the world cannot go on without one."""
        ...

    def close(self) -> None: ...
