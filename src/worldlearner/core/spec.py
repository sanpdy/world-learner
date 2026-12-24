"""What an environment declares about itself before anything runs."""

import dataclasses
from collections.abc import Mapping
from typing import cast

import torch
from torch import Tensor

type Tensors = Mapping[str, Tensor]

EMPTY = -1
"""The occupant of a slot that nobody is in."""


@dataclasses.dataclass(frozen=True)
class Field:
    """One named observation tensor, without its leading world and slot dimensions."""

    shape: tuple[int, ...]
    dtype: torch.dtype = torch.float32
    low: float = float("-inf")
    high: float = float("inf")
    meaning: str = ""


@dataclasses.dataclass(frozen=True)
class Discrete:
    """A choice between named options. The action is the option's index, as int64."""

    options: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Continuous:
    """A float32 vector with the same bounds for every element."""

    size: int
    low: float = -1.0
    high: float = 1.0


@dataclasses.dataclass(frozen=True)
class GroupSpec:
    """Agents that share observation and action definitions."""

    slots: int
    observation: Mapping[str, Field]
    action: Mapping[str, Discrete | Continuous]
    reward_terms: tuple[str, ...] = ("reward",)
    rivals: bool = False
    """They play against each other, so what they earn on average does not show how good they are.
    Then one of them is also measured against others that act at random."""


@dataclasses.dataclass(frozen=True)
class EnvSpec:
    name: str
    groups: Mapping[str, GroupSpec]
    max_ticks: int | None = None
    """The longest an episode can last. None if the world has no limit."""
    determinism: int = 0
    """0: none. 1: same machine and batch size. 2: any batch size. 3: any device."""


def places(mask: Tensor) -> list[tuple[int, ...]]:
    """The indices where `mask` is set, as plain numbers."""
    return [tuple(cast("list[int]", row.tolist())) for row in mask.nonzero()]


def illegal(action: Tensors, group: GroupSpec) -> str | None:
    """Say why a single agent's action does not fit its group, or None if it does."""
    if set(action) != set(group.action):
        return f"expected the parts {sorted(group.action)}, got {sorted(action)}"
    for name, space in group.action.items():
        value = action[name]
        if isinstance(space, Discrete):
            if value.shape != () or value.is_floating_point():
                return f"{name}: expected one whole number"
            if not 0 <= int(value) < len(space.options):
                return f"{name}: {int(value)} is not one of {len(space.options)} options"
        elif value.shape != (space.size,):
            return f"{name}: expected shape ({space.size},), got {tuple(value.shape)}"
        elif not bool(((value >= space.low) & (value <= space.high)).all()):
            return f"{name}: outside {space.low} to {space.high}"
    return None
