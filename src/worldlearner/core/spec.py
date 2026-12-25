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
    rivals: str = ""
    """The reward term that says who won: above 0 for a winner and below 0 for a loser. Empty if
    they do not play against each other. What rivals earn among themselves does not show how good
    they are, so they are measured against others, and can learn from opponents."""
    sides: tuple[int, ...] = ()
    """For rivals, the side that each slot is on, counted from 0 and across all groups: those with
    the same number win and lose together. Empty if the side is the number of the slot, so that slot
    0 of every group is on side 0."""

    def __post_init__(self) -> None:
        if self.rivals and self.rivals not in self.reward_terms:
            known = ", ".join(self.reward_terms)
            raise ValueError(f"rivals must name the reward for winning, which is one of {known}")
        if self.sides and not self.rivals:
            raise ValueError("sides are for rivals, so rivals must name the reward for winning")
        if self.sides and (len(self.sides) != self.slots or min(self.sides) < 0):
            raise ValueError(f"sides must give a number from 0 for each of the {self.slots} slots")

    @property
    def side(self) -> tuple[int, ...]:
        """The side of each slot."""
        return self.sides or tuple(range(self.slots))


@dataclasses.dataclass(frozen=True)
class EnvSpec:
    name: str
    groups: Mapping[str, GroupSpec]
    max_ticks: int | None = None
    """The longest an episode can last. None if the world has no limit."""
    determinism: int = 0
    """0: none. 1: same machine and batch size. 2: any batch size. 3: any device."""
    scripted: tuple[str, ...] = ()
    """Players with fixed rules that come with the world, the weakest first."""

    def __post_init__(self) -> None:
        taken = {side for group in self.rivals.values() for side in group.side}
        if self.rivals and (len(taken) < 2 or taken != set(range(len(taken)))):
            raise ValueError(
                f"{self.name}: rivals need two sides or more, counted from 0, but there are only "
                f"{sorted(taken)}. Say with sides=(0, 0, 1, 1) which side each slot is on"
            )

    @property
    def rivals(self) -> dict[str, GroupSpec]:
        """The groups that play against each other, or against themselves."""
        return {name: group for name, group in self.groups.items() if group.rivals}

    @property
    def sides(self) -> int:
        """How many sides play against each other, or 0 if nobody does."""
        return len({side for group in self.rivals.values() for side in group.side})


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
