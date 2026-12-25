"""Whom rivals meet while they learn, besides the newest version of themselves.

An agent that only plays itself can forget how to beat what it used to do, and may never see a way
of playing that it did not come up with.
"""

import dataclasses
from collections.abc import Mapping

import torch
from torch import Tensor
from torch.func import (  # pyright: ignore[reportMissingTypeStubs]
    functional_call,  # pyright: ignore[reportUnknownVariableType]
    vmap,
)

from worldlearner.core import DenseEnv, Ready, Tensors

from .players import scripted
from .policy import ActorCritic

SAVED = "opponent."


@dataclasses.dataclass(frozen=True)
class Opponents:
    past: int = 0
    """How many earlier versions of itself an agent keeps as opponents."""
    scripted: tuple[str, ...] = ()
    """Players that come with the world."""
    share: float = 0.5
    """In this part of the worlds one agent learns against such an opponent. In the others all
    agents learn against each other."""
    every: int = 500_000
    """How many steps lie between two versions that are kept."""

    habits: float = 0.0
    """How strongly each opponent prefers some actions over others, at random and for one episode.
    So the agent meets many ways of playing, and not only the one that all its versions agree on.
    2 is a lot for a choice between options, and 0.3 for motors."""

    def __post_init__(self) -> None:
        if self.habits < 0:
            raise ValueError("opponents: habits cannot be negative")
        if self.past < 0 or self.every < 1 or not 0 <= self.share <= 1:
            raise ValueError("opponents: past, every and share cannot be negative, or share over 1")

    def __bool__(self) -> bool:
        return self.share > 0 and (self.past > 0 or bool(self.scripted))


class Opposition:
    """Lets opponents play all sides but one in the first worlds, each until the episode there ends.

    Only what the learner itself does may be learned from, and `learns` says where that is, for each
    group of rivals.
    """

    def __init__(
        self,
        env: DenseEnv,
        config: Opponents,
        policies: Mapping[str, ActorCritic],
        random: torch.Generator,
    ) -> None:
        groups = env.spec.rivals
        if not groups:
            raise ValueError(f"{env.spec.name} has no rivals, so nobody can be an opponent")
        self._config, self._random, self._device = config, random, random.device
        self._policies = {name: policies[name] for name in groups}
        self._scripted = [scripted(env, name) for name in config.scripted]
        self._sides = env.spec.sides
        self._side = {k: torch.tensor(g.side, device=self._device) for k, g in groups.items()}
        self._others = {k: _others(g.side, self._sides).to(self._device) for k, g in groups.items()}
        self._worlds = max(1, round(config.share * env.num_worlds))
        self._kept: dict[str, dict[str, Tensor]] = {name: {} for name in groups}
        """The parameters of earlier versions, stacked, for each group."""
        self.count = 0
        if config.past:
            self.keep()
        self._who = torch.zeros(self._worlds, dtype=torch.int64, device=self._device)
        self._mine = self._who.clone()
        """The side of the learner."""
        self._habit = {
            name: torch.zeros(self._worlds, policy.outputs, device=self._device)
            for name, policy in self._policies.items()
        }
        self.learns = {
            name: torch.ones(env.num_worlds, group.slots, dtype=torch.bool, device=self._device)
            for name, group in groups.items()
        }
        self.next(torch.ones(env.num_worlds, dtype=torch.bool, device=self._device))

    def next(self, ended: Tensor) -> None:
        """Where an episode ended, draw another opponent and another side for the learner."""
        size, ended = (self._worlds,), ended[: self._worlds]

        def draw(most: int) -> Tensor:
            return torch.randint(most, size, generator=self._random, device=self._device)

        # A whole team is of the same version.
        self._who = draw(len(self._scripted) + self.count).where(ended, self._who)
        self._mine = draw(self._sides).where(ended, self._mine)
        for name, habit in self._habit.items():
            if self._config.habits:
                drawn = torch.empty_like(habit).normal_(generator=self._random)
                self._habit[name] = (self._config.habits * drawn).where(ended[:, None], habit)
            self.learns[name][: self._worlds] = self._mine[:, None] == self._side[name]

    def replace(
        self, ready: Mapping[str, Ready], chosen: Mapping[str, Tensors]
    ) -> dict[str, dict[str, Tensor]]:
        """What everybody does, once the opponents have chosen for their slots.

        All of it is as `ActorCritic.to_env` returns it.
        """
        sent = {name: dict(parts) for name, parts in chosen.items()}
        for index, player in enumerate(self._scripted):
            theirs = player(ready)
            for name in self._policies:
                self._put(name, sent[name], theirs[name], self._who == index)
        if self.count:
            for name in self._policies:
                theirs = self._remembered(name, ready[name])
                self._put(name, sent[name], theirs, self._who >= len(self._scripted))
        return sent

    def _put(self, name: str, sent: dict[str, Tensor], theirs: Tensors, where: Tensor) -> None:
        for part, value in theirs.items():
            value = value[: self._worlds].to(self._device)
            here = where[:, None] & ~self.learns[name][: self._worlds]
            here = here.view(*here.shape, *[1] * (value.dim() - 2))
            changed = value.where(here, sent[part][: self._worlds])
            sent[part] = torch.cat([changed, sent[part][self._worlds :]])

    def _remembered(self, name: str, ready: Ready) -> dict[str, Tensor]:
        """What the earlier versions do. All of them run at once, and then each world picks one."""

        def rows(values: Tensors) -> dict[str, Tensor]:
            return {k: v[: self._worlds].to(self._device) for k, v in values.items()}

        policy, prefix = self._policies[name], "actor."
        kept = {k: v[: self.count] for k, v in self._kept[name].items()}
        actor = {k.removeprefix(prefix): v for k, v in kept.items() if k.startswith(prefix)}

        def one(parameters: dict[str, Tensor], seen: Tensor) -> Tensor:
            return functional_call(policy.actor, parameters, (seen,))

        # Only the slots that are not the learner's.
        others = self._others[name][self._mine]
        worlds = torch.arange(self._worlds, device=self._device)
        seen = policy.row(rows(ready.observation))[worlds[:, None], others]
        every = vmap(one, in_dims=(0, None))(actor, seen)
        version = (self._who - len(self._scripted)).clamp(min=0)
        mask = {k: v[worlds[:, None], others] for k, v in rows(ready.action_mask or {}).items()}
        spreads = {part: kept[f"spread.{part}"][version][:, None] for part in policy.spread}
        action = policy.choose(
            every[version, worlds] + self._habit[name][:, None], mask, spreads, self._random
        )
        placed: dict[str, Tensor] = {}
        for part, value in policy.to_env(action).items():
            full = value.new_zeros(self._worlds, len(self._side[name]), *value.shape[2:])
            full[worlds[:, None], others] = value
            placed[part] = full
        return placed

    def keep(self) -> None:
        """Remember how the policies play now. Once there is no more room, a random one goes."""
        if self.count < self._config.past:
            place, self.count = self.count, self.count + 1
        else:
            place = int(torch.randint(self.count, (), generator=self._random, device=self._device))
        for name, policy in self._policies.items():
            kept = self._kept[name]
            for part, value in policy.state_dict().items():
                if not part.startswith("critic."):
                    if part not in kept:
                        kept[part] = value.new_zeros(self._config.past, *value.shape)
                    kept[part][place] = value

    def passed(self, before: int, now: int) -> None:
        """The learner went from one step to another."""
        if self._config.past and now // self._config.every > before // self._config.every:
            self.keep()

    def _start(self, name: str) -> str:
        """What the saved names of a group begin with. One group alone needs no name."""
        return SAVED + (f"{name}/" if len(self._policies) > 1 else "")

    def saved(self) -> dict[str, Tensor]:
        return {
            self._start(name) + part: value[: self.count].clone()
            for name, kept in self._kept.items()
            for part, value in kept.items()
        }

    def restore(self, resume: Mapping[str, Tensor]) -> None:
        for name, kept in self._kept.items():
            for part, room in kept.items():
                value = resume.get(self._start(name) + part)
                if value is not None:
                    self.count = min(len(value), self._config.past)
                    room[: self.count] = value[: self.count].to(self._device)


def _others(side: tuple[int, ...], sides: int) -> Tensor:
    """For each side, the slots of a group that are on another one: `[sides, most of them]`.

    If there are fewer on some sides, slots are named twice or, if there are none, wrongly. What
    is chosen for the learner's own slots is never used.
    """
    rows = [[slot for slot, where in enumerate(side) if where != mine] for mine in range(sides)]
    most = max(1, *(len(row) for row in rows))
    return torch.tensor([(row + (row[:1] or [0]) * most)[:most] for row in rows])
