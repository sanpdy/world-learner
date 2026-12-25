"""Playing a policy in an environment and keeping what happened, on one device."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import Tensor

from worldlearner.core import DenseEnv, GroupSpec, Outcome, Ready, Step, Tensors

from .opponents import Opponents, Opposition
from .policy import ActorCritic


@dataclass
class Experience:
    """What one group did. Every tensor starts with `[ticks, worlds, slots]`."""

    observation: dict[str, Tensor]
    successor: dict[str, Tensor]
    mask: dict[str, Tensor]
    action: dict[str, Tensor]
    log_prob: Tensor
    value: Tensor
    reward: Tensor
    acted: Tensor
    """An agent made a decision here, and the world did not fail."""
    terminated: Tensor
    truncated: Tensor
    failed: Tensor
    last_value: Tensor
    """What is still to come after the last tick: `[worlds, slots]`."""


class Tally:
    """Adds up the reward of each agent, and averages it over the agents that have ended."""

    def __init__(self, shape: tuple[int, int], device: torch.device) -> None:
        self.reward = torch.zeros(shape, device=device, dtype=torch.float64)
        self.ticks = torch.zeros(shape, device=device, dtype=torch.float64)
        self._sums = torch.zeros(3, device=device, dtype=torch.float64)

    def add(self, reward: Tensor, present: Tensor, ended: Tensor, failed: Tensor) -> None:
        self.reward += reward
        self.ticks += present
        counted = ended & ~failed
        self._sums += torch.stack(
            [counted.sum(), (self.reward * counted).sum(), (self.ticks * counted).sum()]
        )
        over = ended | failed
        self.reward.masked_fill_(over, 0)
        self.ticks.masked_fill_(over, 0)

    def take(self) -> dict[str, float]:
        """The averages since the last call. Empty if no agent ended."""
        count, reward, ticks = cast("list[float]", self._sums.tolist())
        self._sums.zero_()
        return {"return": reward / count, "length": ticks / count} if count else {}


class Collector:
    """Steps an environment without ever resetting it, `ticks` at a time."""

    def __init__(
        self,
        env: DenseEnv,
        policies: Mapping[str, ActorCritic],
        weights: Mapping[str, Tensor],
        ticks: int,
        seeds: Tensor,
        random: torch.Generator,
        opponents: Opponents | None = None,
        after_step: Callable[[Step], None] | None = None,
    ) -> None:
        self._after_step = after_step
        self.env, self.policies, self.ticks = env, policies, ticks
        self._weights, self._random = weights, random
        self._device = random.device
        self._ready = self._here(env.reset(seeds.to(env.device)))
        self.opposition = Opposition(env, opponents, policies, random) if opponents else None
        self.tallies = {
            name: Tally((env.num_worlds, group.slots), self._device)
            for name, group in env.spec.groups.items()
        }
        self.failures = torch.zeros((), dtype=torch.int64, device=self._device)
        self._kept = {name: self._blank(group) for name, group in env.spec.groups.items()}

    def _here(self, ready: Mapping[str, Ready]) -> dict[str, Ready]:
        return {name: _moved(value, self._device) for name, value in ready.items()}

    def _blank(self, group: GroupSpec) -> Experience:
        shape = (self.ticks, self.env.num_worlds, group.slots)

        def zeros(*more: int, dtype: torch.dtype = torch.float32) -> Tensor:
            return torch.zeros((*shape, *more), dtype=dtype, device=self._device)

        fields = group.observation.items()
        return Experience(
            observation={k: zeros(*f.shape, dtype=f.dtype) for k, f in fields},
            successor={k: zeros(*f.shape, dtype=f.dtype) for k, f in fields},
            mask={},
            action={},
            log_prob=zeros(),
            value=zeros(),
            reward=zeros(),
            acted=zeros(dtype=torch.bool),
            terminated=zeros(dtype=torch.bool),
            truncated=zeros(dtype=torch.bool),
            failed=zeros(dtype=torch.bool),
            last_value=zeros()[0],
        )

    @torch.no_grad()
    def collect(self) -> dict[str, Experience]:
        """Play on from where the last call stopped. The next call reuses the memory."""
        for tick in range(self.ticks):
            sent: dict[str, dict[str, Tensor]] = {}
            for name, ready in self._ready.items():
                policy, kept = self.policies[name], self._kept[name]
                choice = policy.act(ready.observation, ready.action_mask, self._random)
                _put(kept.observation, tick, ready.observation, self.ticks)
                _put(kept.mask, tick, ready.action_mask or {}, self.ticks)
                _put(kept.action, tick, choice.action, self.ticks)
                kept.log_prob[tick], kept.value[tick] = choice.log_prob, choice.value
                kept.acted[tick] = ready.active
                sent[name] = policy.to_env(choice.action)
            if self.opposition:
                sent = self.opposition.replace(self._ready, sent)
                for name, learns in self.opposition.learns.items():
                    self._kept[name].acted[tick] &= learns
            actions = {
                name: {part: value.to(self.env.device) for part, value in parts.items()}
                for name, parts in sent.items()
            }
            step = self.env.step(actions)
            if self._after_step:
                self._after_step(step)
            self._keep(tick, step)
        for name, ready in self._ready.items():
            self._kept[name].last_value = self.policies[name].value(ready.observation)
        return self._kept

    def _keep(self, tick: int, step: Step) -> None:
        error = step.world_error.to(self._device) != 0
        self.failures += error.sum()
        for name, there in step.outcome.items():
            out, kept = _moved(there, self._device), self._kept[name]
            failed = error[:, None].expand_as(out.terminated)
            # A failed world may hold numbers that are not finite, and they must not spread.
            kept.reward[tick] = (out.reward_terms * self._weights[name]).sum(-1).where(~failed, 0)
            kept.terminated[tick], kept.truncated[tick] = out.terminated, out.truncated
            kept.failed[tick] = failed
            kept.acted[tick] &= ~failed
            _put(kept.successor, tick, out.successor, self.ticks)
            # Reported as the world pays it, so that changing the weights keeps it comparable.
            present = out.occupant >= 0
            if self.opposition and name in self.opposition.learns:
                present = present & self.opposition.learns[name]
            ended = (out.terminated | out.truncated) & present
            self.tallies[name].add(out.reward.where(~failed, 0), present, ended, failed)
        self._ready = self._here(step.ready)
        if self.opposition:
            self.opposition.next(step.world_ended.to(self._device))


def _put(store: dict[str, Tensor], tick: int, values: Tensors, ticks: int) -> None:
    for name, value in values.items():
        if name not in store:
            store[name] = value.new_zeros((ticks, *value.shape))
        store[name][tick] = value


def _moved[T: (Ready, Outcome)](values: T, device: torch.device) -> T:
    """The same values with every tensor on `device`. No copy if it is there already."""

    def move(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {k: v.to(device) for k, v in cast("Tensors", value).items()}
        return value if value is None else value.to(device)

    return values._replace(**{name: move(value) for name, value in values._asdict().items()})
