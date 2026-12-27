"""The contract for worlds that tick: every world advances together, one step at a time.

Tensors are shaped `[worlds, slots, ...]` on the environment's device. They are read-only and valid
until the next `step`; whoever wants to keep one copies it.
"""

from collections.abc import Mapping, Sequence
from typing import NamedTuple, Protocol, runtime_checkable

import torch
from torch import Tensor

from .spec import EnvSpec, Tensors


class Ready(NamedTuple):
    """What a group needs in order to act now."""

    observation: Tensors
    active: Tensor
    """Someone is here and must act. An agent waiting for its turn is present but not active."""
    occupant: Tensor
    """Who is in each slot, or EMPTY. An identity is never used twice in the same world."""
    is_first: Tensor
    """This agent has not acted before, so recurrent state must be cleared."""
    action_mask: Tensors | None = None
    """For each discrete part, which options are legal: `[worlds, slots, options]`."""


class Outcome(NamedTuple):
    """What the last step led to, for the agents that were present before it."""

    occupant: Tensor
    reward: Tensor
    reward_terms: Tensor
    """`[worlds, slots, terms]`, in the order the group declares. They add up to `reward`."""
    terminated: Tensor
    """Final for this agent: the future is worth nothing. Wins if both endings are set."""
    truncated: Tensor
    """Cut off: the future still had value, estimated from `successor`."""
    successor: Tensors
    """What the agent would have seen next, always from before any reset or refill.

    So it can differ from the next observation of an agent that goes on beside a newcomer."""
    successor_valid: Tensor


class Step(NamedTuple):
    outcome: Mapping[str, Outcome]
    ready: Mapping[str, Ready]
    """From after any reset: a finished world has already started its next episode."""
    world_ended: Tensor
    world_error: Tensor
    """0, or a nonzero code when the simulator ran out of room or produced a bad number."""
    elapsed_ticks: Tensor
    """Ticks since each world's current episode began, so 0 in a world that just reset."""


class DenseEnv(Protocol):
    @property
    def spec(self) -> EnvSpec: ...
    @property
    def num_worlds(self) -> int: ...
    @property
    def device(self) -> torch.device: ...
    def reset(self, seeds: Tensor) -> Mapping[str, Ready]:
        """Start every world. `seeds` holds one int64 per world."""
        ...

    def step(self, actions: Mapping[str, Tensors]) -> Step: ...
    def close(self) -> None: ...


@runtime_checkable
class HasScripted(Protocol):
    """An environment that comes with players of its own, as `EnvSpec.scripted` lists them."""

    def play_as(self, name: str) -> Mapping[str, Tensors]:
        """What this player would do now, in every slot of every world."""
        ...


@runtime_checkable
class Telling(Protocol):
    """An environment that says more than rewards: what happened, and how things stand."""

    @property
    def happened(self) -> Mapping[str, Tensors]:
        """For each group, the named moments of the last step, true for whom they happened to."""
        ...

    def figures(self, world: int) -> Mapping[str, float]:
        """The numbers of one world as it is now, such as its score or how many live there."""
        ...


@runtime_checkable
class Lasting(Protocol):
    """An environment that can be put away, and later goes on as if nothing had happened."""

    def keep(self) -> Tensors:
        """Everything that it remembers, as copies."""
        ...

    def go_on(self, kept: Tensors) -> Mapping[str, Ready]:
        """Used instead of `reset`, by an environment with the same settings."""
        ...


class Power(NamedTuple):
    """Something that a person can do to a world that is running, from outside of it."""

    name: str
    about: str
    group: str = ""
    """Powers of the same group are shown together."""
    brush: float = 0.0
    """How far around a place it works at first, in metres. Below 0 it needs no place at all."""
    picture: tuple[str, ...] = ()
    """Rows of letters, as in the pictures of the scene."""


@runtime_checkable
class Playable(Protocol):
    """An environment that can go on for as long as somebody watches, and that they can change."""

    @property
    def powers(self) -> Sequence[Power]: ...

    def wield(self, name: str, world: int, x: float, y: float, size: float) -> None:
        """Use a power at a place. It shows after the next step."""
        ...

    def endless(self) -> None:
        """From now on, no episode ends because its time is up."""
        ...
