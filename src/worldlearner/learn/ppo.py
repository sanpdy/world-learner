"""Proximal policy optimization (Schulman et al., 2017), for one or more groups of agents."""

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any, cast

import torch
from torch import Tensor, nn

from worldlearner.core import DenseEnv, EnvSpec, Step, seeds

from .collector import Collector, Experience
from .opponents import Opponents
from .policy import Activation, ActorCritic


@dataclasses.dataclass(frozen=True)
class PPOConfig:
    ticks: int = 32
    """How long to play between updates."""
    epochs: int = 10
    batches: int = 4
    """Gradient steps per epoch."""
    rate: float = 3e-4
    discount: float = 0.99
    """Per tick."""
    smoothing: float = 0.95
    """Lambda of the advantage estimate, per decision."""
    clip: float = 0.2
    entropy: float = 0.0
    critic: float = 0.5
    max_gradient: float = 0.5
    anneal: bool = True
    """Lower the learning rate and the clip range in a straight line to 0."""
    policy_change: float = 0.0
    """Adapt the learning rate, so that each gradient step changes the policy by about this much.
    0.01 suits most worlds. It starts at `rate`, and `anneal` no longer counts. 0 turns it off."""
    normalize: bool = False
    """Scale observations by how they have been so far. It helps most with bodies that have many
    joints. Boards, maps and pictures stay as they are."""
    activation: Activation = "tanh"
    hidden: tuple[int, ...] = (64, 64)
    channels: tuple[int, ...] = ()
    """Convolutions for observations that are boards, maps or pictures: 3 dimensions, of which the
    first is the layers. Without any, each place is learned on its own."""

    def __post_init__(self) -> None:
        if min(self.ticks, self.epochs, self.batches) < 1:
            raise ValueError("ticks, epochs and batches must be at least 1")
        if not (0 <= self.discount <= 1 and 0 <= self.smoothing <= 1):
            raise ValueError("discount and smoothing must be between 0 and 1")
        if min((*self.hidden, *self.channels), default=1) < 1:
            raise ValueError("hidden and channels must be at least 1")
        if self.policy_change < 0:
            raise ValueError("policy_change cannot be negative")
        if self.rate <= 0 or self.clip <= 0:
            raise ValueError("rate and clip must be above 0")


def advantages(e: Experience, successor_value: Tensor, discount: float, smoothing: float) -> Tensor:
    """Generalized advantage estimates at the ticks where an agent acted.

    `successor_value` is read only where an agent was cut off. An agent that waits its turn passes
    the reward it gets meanwhile, and the future, back to its last decision.
    """
    result = torch.zeros_like(e.value)
    future, ahead = e.last_value, torch.zeros_like(e.last_value)
    for t in reversed(range(len(e.value))):
        cut = successor_value[t].where(e.truncated[t], future)
        future = cut.masked_fill(e.terminated[t], 0)
        ahead = ahead.masked_fill(e.terminated[t] | e.truncated[t], 0)
        total = e.reward[t] + discount * future
        result[t] = total - e.value[t] + discount * smoothing * ahead
        # What happened in a failed world is unknown, so stop at the estimate from before it.
        ahead = result[t].where(e.acted[t], discount * ahead).masked_fill(e.failed[t], 0)
        future = e.value[t].where(e.acted[t] | e.failed[t], total)
    return result


def objective(
    policy: ActorCritic, e: Experience, rows: Tensor, advantage: Tensor, clip: float, c: PPOConfig
) -> tuple[Tensor, dict[str, Tensor]]:
    """The loss on the decisions `rows`, which index the flattened experience."""

    def pick(values: Mapping[str, Tensor]) -> dict[str, Tensor]:
        return {name: value.flatten(0, 2)[rows] for name, value in values.items()}

    log_prob, entropy, value = policy.judge(
        pick(e.observation), pick(e.mask) or None, pick(e.action)
    )
    gain = advantage.flatten()[rows]
    target = gain + e.value.flatten()[rows]
    if len(rows) > 1:
        gain = (gain - gain.mean()) / (gain.std() + 1e-8)
    change = log_prob - e.log_prob.flatten()[rows]
    ratio = change.exp()
    actor = -torch.min(ratio * gain, ratio.clamp(1 - clip, 1 + clip) * gain).mean()
    critic = (value - target).square().mean()
    spread = entropy.mean()
    loss = actor + c.critic * critic - c.entropy * spread
    with torch.no_grad():
        report = {
            "value_loss": critic.detach(),
            "entropy": spread.detach(),
            "policy_change": (ratio - 1 - change).mean(),
            "clipped": ((ratio - 1).abs() > clip).float().mean(),
        }
    return loss, report


class PPO:
    """Learns one policy per group. All agents of a group share it."""

    def __init__(
        self,
        env: DenseEnv,
        config: PPOConfig,
        *,
        steps: int,
        seed: int,
        reward_weights: Mapping[str, float] | None = None,
        device: torch.device | str | None = None,
        attempt: int = 0,
        opponents: Opponents | None = None,
        after_step: Callable[[Step], None] | None = None,
    ) -> None:
        self.config, self.steps, self.step = config, steps, 0
        """`step` counts the decisions learned from, by all agents together."""
        self._device = torch.device(device or env.device)
        weights = _weights(env.spec, reward_weights or {}, self._device)
        with torch.random.fork_rng():
            torch.manual_seed(int(seeds(seed, "network", 1)[0]))
            self.policies = make_policies(env.spec, config).to(self._device)
        self._random = torch.Generator(self._device)
        self._random.manual_seed(int(seeds(seed, "actions", 1, attempt)[0]))
        # Each policy has its own rate, since they may adapt differently.
        self._rates = {
            name: torch.tensor(config.rate, device=self._device) for name in self.policies
        }
        self._optimizer = torch.optim.Adam(
            [
                {"params": list(policy.parameters()), "lr": self._rates[name]}
                for name, policy in self.policies.items()
            ],
            eps=1e-5,
            fused=True,
        )
        self._collector = Collector(
            env,
            policies_by_group(self.policies),
            weights,
            config.ticks,
            seeds(seed, "worlds", env.num_worlds, attempt),
            self._random,
            opponents,
            after_step,
        )

    def advance(self) -> dict[str, float]:
        """Play for a while, learn from it, and report."""
        config = self.config
        falls = config.anneal and not config.policy_change
        left = max(0.0, 1 - self.step / self.steps) if falls else 1.0
        if not config.policy_change:
            for rate in self._rates.values():
                rate.fill_(config.rate * left)
        report: dict[str, float] = {}
        before = self.step
        # Decisions of different groups are learned from separately: they have separate policies.
        for name, experience in self._collector.collect().items():
            policy = policies_by_group(self.policies)[name]
            rows = experience.acted.flatten().nonzero()[:, 0]
            self.step += len(rows)
            for key, value in self._collector.tallies[name].take().items():
                report[f"{name}/{key}"] = value
            if len(rows):
                self._refuse_nonsense(name, experience, rows)
                learned = self._learn(
                    policy, experience, rows, config.clip * left, self._rates[name]
                )
                report |= {f"{name}/{key}": value for key, value in learned.items()}
                if config.normalize:
                    # Only now, so that it learned with the same scales as it acted.
                    seen = experience.observation.items()
                    policy.notice({k: v.flatten(0, 2)[rows] for k, v in seen})
        if self._collector.opposition:
            self._collector.opposition.passed(before, self.step)
        report["failed_worlds"] = float(self._collector.failures)
        self._collector.failures.zero_()
        return report

    def _refuse_nonsense(self, name: str, e: Experience, rows: Tensor) -> None:
        """One number that is not finite would ruin everything that was learned, and not be seen."""
        found = {
            "a reward": e.reward,
            **{f"what it sees ({k})": v for k, v in e.observation.items()},
        }
        fine = torch.stack([v.flatten(0, 2)[rows].isfinite().all() for v in found.values()])
        if not fine.all():
            bad = [
                what
                for what, good in zip(found, cast("list[bool]", fine.tolist()), strict=True)
                if not good
            ]
            raise ValueError(
                f"{name}: {' and '.join(bad)} was not a finite number. That often comes from "
                "dividing by zero. Nothing was learned from it, and wl check can say more"
            )

    def _learn(
        self, policy: ActorCritic, e: Experience, rows: Tensor, clip: float, rate: Tensor
    ) -> dict[str, float]:
        advantage = advantages(
            e, _after_cuts(policy, e), self.config.discount, self.config.smoothing
        )
        reports: list[dict[str, Tensor]] = []
        for _ in range(self.config.epochs):
            order = torch.randperm(len(rows), generator=self._random, device=self._device)
            for batch in rows[order].chunk(self.config.batches):
                loss, report = objective(policy, e, batch, advantage, clip, self.config)
                self._optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), self.config.max_gradient)
                if goal := self.config.policy_change:
                    change = report["policy_change"]
                    faster = torch.where(change < goal / 2, 1.5, 1.0)
                    change_by = torch.where(change > goal * 2, 1 / 1.5, faster)
                    rate.mul_(change_by).clamp_(1e-5, 1e-2)
                self._optimizer.step()
                reports.append(report)
        names = list(reports[0])
        means = torch.stack([torch.stack([r[name] for name in names]) for r in reports]).mean(0)
        return dict(zip(names, cast("list[float]", means.tolist()), strict=True))

    def saved(self) -> tuple[dict[str, Tensor], dict[str, Tensor], dict[str, Any]]:
        """The policy, the rest that training needs, and plain values."""
        resume = {
            f"optimizer.{index}.{name}": value
            for index, values in self._optimizer.state_dict()["state"].items()
            for name, value in values.items()
        }
        if self._collector.opposition:
            resume |= self._collector.opposition.saved()
        rates = {name: float(rate) for name, rate in self._rates.items()}
        return self.policies.state_dict(), resume, {"step": self.step, "rates": rates}

    def restore(
        self, policy: Mapping[str, Tensor], resume: Mapping[str, Tensor], state: Mapping[str, Any]
    ) -> None:
        """Go on from what `saved` returned. The worlds start new episodes."""
        self.policies.load_state_dict(policy)
        self.step = int(state["step"])
        for name, rate in state.get("rates", {}).items():
            self._rates[name].fill_(rate)
        groups = self._optimizer.state_dict()["param_groups"]
        kept: dict[int, dict[str, Tensor]] = {}
        if self._collector.opposition:
            self._collector.opposition.restore(resume)
        for key, value in resume.items():
            if not key.startswith("optimizer."):
                continue
            _, index, name = key.split(".")
            kept.setdefault(int(index), {})[name] = value
        self._optimizer.load_state_dict({"state": kept, "param_groups": groups})
        for group, rate in zip(self._optimizer.param_groups, self._rates.values(), strict=True):
            group["lr"] = rate  # loading made a copy, which would never change again


def make_policies(spec: EnvSpec, config: PPOConfig) -> nn.ModuleDict:
    return nn.ModuleDict(
        {
            name: ActorCritic(
                group, config.hidden, config.channels, config.activation, config.normalize
            )
            for name, group in spec.groups.items()
        }
    )


def policies_by_group(policies: nn.ModuleDict) -> dict[str, ActorCritic]:
    return {name: p for name, p in policies.items() if isinstance(p, ActorCritic)}


@torch.no_grad()
def _after_cuts(policy: ActorCritic, e: Experience) -> Tensor:
    """The value of what an agent would have seen next, where it was cut off, and 0 elsewhere."""
    values = torch.zeros_like(e.value)
    cut = (e.truncated & ~e.terminated & ~e.failed).nonzero(as_tuple=True)
    if len(cut[0]):
        values[cut] = policy.value({name: value[cut] for name, value in e.successor.items()})
    return values


def _weights(spec: EnvSpec, given: Mapping[str, float], device: torch.device) -> dict[str, Tensor]:
    known = {term for group in spec.groups.values() for term in group.reward_terms}
    if unknown := set(given) - known:
        raise ValueError(f"{spec.name} has no reward terms {sorted(unknown)}, only {sorted(known)}")
    return {
        name: torch.tensor([given.get(term, 1.0) for term in group.reward_terms], device=device)
        for name, group in spec.groups.items()
    }
