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
    """Seats opponents in the first worlds. Each stays until the episode there ends.

    Only what the learner itself does may be learned from, and `learns` says where that is.
    """

    def __init__(
        self,
        env: DenseEnv,
        config: Opponents,
        policies: Mapping[str, ActorCritic],
        random: torch.Generator,
    ) -> None:
        rivals = [name for name, group in env.spec.groups.items() if group.rivals]
        if len(rivals) != 1 or env.spec.groups[rivals[0]].slots < 2:
            raise ValueError(f"{env.spec.name} needs one group of rivals to have opponents")
        self.group, self._config, self._random = rivals[0], config, random
        self._policy, self._device = policies[self.group], random.device
        self._scripted = [scripted(env, name) for name in config.scripted]
        self._slots = env.spec.groups[self.group].slots
        self._worlds = max(1, round(config.share * env.num_worlds))
        self._kept: dict[str, Tensor] = {}
        """The parameters of earlier versions, stacked."""
        self.count = 0
        if config.past:
            self.keep()
        self._who = torch.zeros(self._worlds, dtype=torch.int64, device=self._device)
        self._seat = self._who.clone()
        self._habit = torch.zeros(self._worlds, self._policy.outputs, device=self._device)
        self.learns = torch.ones(env.num_worlds, self._slots, dtype=torch.bool, device=self._device)
        self.next(torch.ones(env.num_worlds, dtype=torch.bool, device=self._device))

    def next(self, ended: Tensor) -> None:
        """Where an episode ended, draw another opponent and another seat for the learner."""
        size, ended = (self._worlds,), ended[: self._worlds]

        def draw(most: int) -> Tensor:
            return torch.randint(most, size, generator=self._random, device=self._device)

        self._who = draw(len(self._scripted) + self.count).where(ended, self._who)
        self._seat = draw(self._slots).where(ended, self._seat)
        if self._config.habits:
            habit = torch.empty_like(self._habit).normal_(generator=self._random)
            self._habit = (self._config.habits * habit).where(ended[:, None], self._habit)
        slots = torch.arange(self._slots, device=self._device)
        self.learns[: self._worlds] = self._seat[:, None] == slots

    def replace(self, ready: Mapping[str, Ready], chosen: Tensors) -> dict[str, Tensor]:
        """What the group does, once the opponents have chosen for their slots.

        All of it is as `ActorCritic.to_env` returns it.
        """
        sent = dict(chosen)
        for index, player in enumerate(self._scripted):
            self._put(sent, player(ready)[self.group], self._who == index)
        if self.count:
            self._put(sent, self._remembered(ready[self.group]), self._who >= len(self._scripted))
        return sent

    def _put(self, sent: dict[str, Tensor], theirs: Tensors, where: Tensor) -> None:
        for part, value in theirs.items():
            value = value[: self._worlds].to(self._device)
            here = where[:, None] & ~self.learns[: self._worlds]
            here = here.view(*here.shape, *[1] * (value.dim() - 2))
            changed = value.where(here, sent[part][: self._worlds])
            sent[part] = torch.cat([changed, sent[part][self._worlds :]])

    def _remembered(self, ready: Ready) -> dict[str, Tensor]:
        """What the earlier versions do. All of them run at once, and then each world picks one."""

        def rows(values: Tensors) -> dict[str, Tensor]:
            return {k: v[: self._worlds].to(self._device) for k, v in values.items()}

        policy, prefix = self._policy, "actor."
        kept = {k: v[: self.count] for k, v in self._kept.items()}
        actor = {k.removeprefix(prefix): v for k, v in kept.items() if k.startswith(prefix)}

        def one(parameters: dict[str, Tensor], seen: Tensor) -> Tensor:
            return functional_call(policy.actor, parameters, (seen,))

        # Only the slots that are not the learner's.
        others = torch.arange(1, self._slots, device=self._device) + self._seat[:, None]
        others = others % self._slots
        worlds = torch.arange(self._worlds, device=self._device)
        seen = policy.row(rows(ready.observation))[worlds[:, None], others]
        every = vmap(one, in_dims=(0, None))(actor, seen)
        version = (self._who - len(self._scripted)).clamp(min=0)
        mask = {k: v[worlds[:, None], others] for k, v in rows(ready.action_mask or {}).items()}
        spreads = {name: kept[f"spread.{name}"][version][:, None] for name in policy.spread}
        action = policy.choose(
            every[version, worlds] + self._habit[:, None], mask, spreads, self._random
        )
        placed: dict[str, Tensor] = {}
        for part, value in policy.to_env(action).items():
            full = value.new_zeros(self._worlds, self._slots, *value.shape[2:])
            full[worlds[:, None], others] = value
            placed[part] = full
        return placed

    def keep(self) -> None:
        """Remember how the policy plays now. Once there is no more room, a random one goes."""
        if self.count < self._config.past:
            place, self.count = self.count, self.count + 1
        else:
            place = int(torch.randint(self.count, (), generator=self._random, device=self._device))
        for name, value in self._policy.state_dict().items():
            if not name.startswith("critic."):
                if name not in self._kept:
                    self._kept[name] = value.new_zeros(self._config.past, *value.shape)
                self._kept[name][place] = value

    def passed(self, before: int, now: int) -> None:
        """The learner went from one step to another."""
        if self._config.past and now // self._config.every > before // self._config.every:
            self.keep()

    def saved(self) -> dict[str, Tensor]:
        return {SAVED + name: value[: self.count].clone() for name, value in self._kept.items()}

    def restore(self, resume: Mapping[str, Tensor]) -> None:
        for name, value in resume.items():
            if name.startswith(SAVED) and self._config.past:
                count = min(len(value), self._config.past)
                self._kept[name.removeprefix(SAVED)][:count] = value[:count].to(self._device)
                self.count = count
