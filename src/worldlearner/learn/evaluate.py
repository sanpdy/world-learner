"""Measuring a policy without teaching it."""

import statistics
from collections.abc import Callable, Mapping
from typing import NamedTuple, cast

import torch
from torch import Tensor

from worldlearner.core import DenseEnv, Telling
from worldlearner.core.spec import places

from .players import Player, learned, seated
from .policy import ActorCritic


class Played(NamedTuple):
    returns: dict[str, list[float]]
    """For each group, the reward each agent earned, as the world pays it."""
    lengths: dict[str, list[int]]
    terms: dict[str, dict[str, float]]
    """For each group, what an agent earned on average from each reward term."""
    failed_worlds: int
    unfinished_worlds: int
    scores: dict[str, list[float]]
    """For each group of rivals: 1 for a win, 0.5 for a draw and 0 for a loss of each agent."""
    seats: dict[str, list[tuple[int, int]]]
    """The world and the slot of each agent, in the same order."""
    events: dict[str, dict[str, float]]
    """For each group, how often each named moment happened, on average in an episode."""
    course: list[dict[str, float]]
    """The numbers of the world at a few moments: the `tick`, which share of the episodes was still
    `going_on`, and the average of each number among some of those."""


MOMENTS, LOOKED_AT = 5, 16
"""How often to look at the numbers of a world, and of how many worlds."""


def play(
    env: DenseEnv,
    policies: Mapping[str, ActorCritic],
    seeds: Tensor,
    *,
    random: torch.Generator | None = None,
    limit: int = 100_000,
    after_step: Callable[[], None] = lambda: None,
    others: Player | None = None,
) -> Played:
    """Play one episode in every world, and count every agent that took part.

    Without `random` the policies always choose the most likely action.
    With `others`, only one side follows the policies, in every world another one. The others play
    the rest, and are not counted. Where nobody has rivals, a side is one agent of each group.
    """
    player = learned(env, policies, random)
    if others is None:
        return watch(env, player, seeds, limit=limit, after_step=after_step)
    counted = {name: _turns(env, name) for name in env.spec.groups}
    who = {name: (~value).long() for name, value in counted.items()}
    player = seated([player, others], who)
    return watch(env, player, seeds, limit=limit, after_step=after_step, counted=counted)


def _turns(env: DenseEnv, name: str) -> Tensor:
    """The slots of a group that are on side 0 in the first world, on side 1 in the next, ..."""
    group = env.spec.groups[name]
    worlds = torch.arange(env.num_worlds, device=env.device)[:, None]
    if env.spec.rivals and not group.rivals:  # they take no side, and are the same for everybody
        return torch.ones(env.num_worlds, group.slots, dtype=torch.bool, device=env.device)
    sides = env.spec.sides or group.slots
    return torch.tensor(group.side, device=env.device) == worlds % sides


@torch.no_grad()
def watch(
    env: DenseEnv,
    player: Player,
    seeds: Tensor,
    *,
    limit: int = 100_000,
    after_step: Callable[[], None] = lambda: None,
    counted: Mapping[str, Tensor] | None = None,
) -> Played:
    """Let a player play one episode in every world, and count the agents that `counted` marks.

    Exactly one episode each, because stopping after a number of episodes would favour short ones.
    `after_step` is called after the reset and after every step, for example to record the scene.
    """
    ready = env.reset(seeds.to(env.device))
    after_step()
    open_worlds = torch.ones(env.num_worlds, dtype=torch.bool, device=env.device)
    failed = 0
    reward = {k: torch.zeros_like(r.occupant, dtype=torch.float64) for k, r in ready.items()}
    ticks = {k: torch.zeros_like(r.occupant) for k, r in ready.items()}
    parts = {
        k: reward[k].new_zeros(*r.occupant.shape, len(env.spec.groups[k].reward_terms))
        for k, r in ready.items()
    }
    earned = {k: part.sum((0, 1)) for k, part in parts.items()}
    returns: dict[str, list[float]] = {name: [] for name in ready}
    lengths: dict[str, list[int]] = {name: [] for name in ready}
    scores: dict[str, list[float]] = {k: [] for k in ready if env.spec.groups[k].rivals}
    seats: dict[str, list[tuple[int, int]]] = {name: [] for name in ready}
    telling = env if isinstance(env, Telling) else None
    happened: dict[str, dict[str, Tensor]] = {name: {} for name in ready}
    last = (env.spec.max_ticks or 0) - 1  # the numbers after it are those of the next episode
    moments = {round(last * i / (MOMENTS - 1)) for i in range(MOMENTS)} if last > 0 else {0}
    course = [_look(telling, open_worlds, 0)] if telling else []
    for tick in range(1, limit + 1):
        step = env.step(player(ready))
        after_step()
        for name, named in telling.happened.items() if telling else ():
            here = open_worlds[:, None] & (counted[name] if counted else True)
            for event, mask in named.items():
                total = happened[name].get(event, 0)
                happened[name][event] = total + (mask & here).sum()
        ready = step.ready
        error = (step.world_error != 0) & open_worlds
        failed += int(error.sum())
        for name, out in step.outcome.items():
            here = open_worlds[:, None] & (out.occupant >= 0)
            if counted:
                here = here & counted[name]
            reward[name] += out.reward.where(here, 0)
            ticks[name] += here
            parts[name] += out.reward_terms.where(here[..., None], 0)
            ended = (out.terminated | out.truncated) & here
            over = ended & ~error[:, None]
            returns[name] += reward[name][over].tolist()
            lengths[name] += ticks[name][over].tolist()
            seats[name] += cast("list[tuple[int, int]]", places(over))
            if term := env.spec.groups[name].rivals:
                won = parts[name][..., env.spec.groups[name].reward_terms.index(term)][over]
                scores[name] += ((won.sign() + 1) / 2).tolist()
            earned[name] += parts[name][over].sum(0)
            parts[name].masked_fill_(ended[..., None], 0)
            reward[name].masked_fill_(ended, 0)
            ticks[name].masked_fill_(ended, 0)
        open_worlds &= ~step.world_ended & ~error
        if not open_worlds.any():
            break
        if telling and tick in moments:
            course.append(_look(telling, open_worlds, tick))
    terms: dict[str, dict[str, float]] = {}
    for name, group in env.spec.groups.items():
        means = cast("list[float]", (earned[name] / max(1, len(returns[name]))).tolist())
        terms[name] = dict(zip(group.reward_terms, means, strict=True))
    events = {
        name: {event: float(total) / env.num_worlds for event, total in named.items()}
        for name, named in happened.items()
    }
    course = [moment for moment in course if len(moment) > 2]
    left = int(open_worlds.sum())
    return Played(returns, lengths, terms, failed, left, scores, seats, events, course)


def _look(world: Telling, going_on: Tensor, tick: int) -> dict[str, float]:
    """The average of the numbers of some worlds."""
    chosen = cast("list[int]", going_on.nonzero()[:LOOKED_AT, 0].tolist())
    seen = [world.figures(number) for number in chosen]
    means = {name: statistics.fmean(figures[name] for figures in seen) for name in seen[0]}
    return {"tick": tick, "going_on": float(going_on.float().mean()), **means}
