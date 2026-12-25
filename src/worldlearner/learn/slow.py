"""Players that need time to think, in a world that does not wait for them."""

import dataclasses
import random
from collections.abc import Callable, Iterator, Mapping, Sequence

import torch

from worldlearner.core import Decision, Discrete, EnvSpec, EventEnv, Events, Reply, Tensors

from .policy import ActorCritic

type Thinker = Callable[[Sequence[Decision]], Sequence[Tensors]]
"""Answers requests, each with one action. It can be a policy, a person or a language model."""


@dataclasses.dataclass(frozen=True)
class Pace:
    """How slow and unreliable the answers are."""

    ticks: tuple[int, int] = (0, 0)
    """The shortest and the longest time that an answer takes."""
    silent: float = 0.0
    """How often there is no answer at all."""
    mistaken: float = 0.0
    """How often an answer is any option at random, whether it is allowed or not."""

    def __post_init__(self) -> None:
        if not 0 <= self.ticks[0] <= self.ticks[1]:
            raise ValueError("ticks must be the shortest time and then the longest")
        if not (0 <= self.silent <= 1 and 0 <= self.mistaken <= 1):
            raise ValueError("silent and mistaken are parts of all answers, from 0 to 1")


def thinks(policies: Mapping[str, ActorCritic], noise: torch.Generator | None) -> Thinker:
    """Answers with policies. Without `noise`, always with the most likely action."""

    @torch.no_grad()
    def answer(asked: Sequence[Decision]) -> Sequence[Tensors]:
        answers: dict[int, Tensors] = {}
        for name, policy in policies.items():
            mine = [d for d in asked if d.group == name]
            if not mine:
                continue
            device = next(policy.parameters()).device
            seen = _together([d.observation for d in mine], device)
            masks = _together([d.allowed or {} for d in mine], device)
            chosen = policy.to_env(policy.act(seen, masks, noise).action)
            for row, decision in enumerate(mine):
                answers[decision.request] = {k: v[row] for k, v in chosen.items()}
        return [answers[d.request] for d in asked]

    return answer


def _together(rows: Sequence[Tensors], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: torch.stack([row[name] for row in rows]).to(device) for name in rows[0]}


def converse(
    env: EventEnv,
    thinker: Thinker,
    seeds: Sequence[int],
    *,
    until: float,
    pace: Pace = Pace(),
    seed: int = 0,
) -> Iterator[Events]:
    """Let a thinker live in a world, and return everything that happens, one tick at a time.

    An answer is about what was there when it was asked for, and arrives `pace.ticks` later. By then
    the request may have ended. It is sent all the same, and the world refuses it.
    """
    dice = random.Random(seed)
    on_the_way: list[tuple[float, Reply]] = []
    now = env.reset(seeds)
    yield now
    while now.time < until:
        if now.decisions:
            for decision, action in zip(now.decisions, thinker(now.decisions), strict=True):
                late, luck = dice.randint(*pace.ticks), dice.random()
                if luck < pace.silent:
                    continue
                if luck < pace.silent + pace.mistaken:
                    action = _anything(env.spec, decision.group, dice)
                on_the_way.append((now.time + late, Reply(decision.request, action)))
        due = [reply for time, reply in on_the_way if time <= now.time]
        on_the_way = [(time, reply) for time, reply in on_the_way if time > now.time]
        now = env.advance(due, now.time + 1)
        yield now


def _anything(spec: EnvSpec, group: str, dice: random.Random) -> Tensors:
    return {
        name: torch.tensor(dice.randrange(len(space.options)))
        if isinstance(space, Discrete)
        else torch.tensor([dice.uniform(space.low, space.high) for _ in range(space.size)])
        for name, space in spec.groups[group].action.items()
    }
