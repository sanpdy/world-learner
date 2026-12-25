"""Measuring a policy without teaching it."""

from collections.abc import Callable, Mapping
from typing import NamedTuple, cast

import torch
from torch import Tensor

from worldlearner.core import DenseEnv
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
    With `others`, only one agent of each group follows its policy, in every world another slot. The
    others play the rest, and are not counted.
    """
    player = learned(env, policies, random)
    if others is None:
        return watch(env, player, seeds, limit=limit, after_step=after_step)
    who = {name: (_turns(env, group.slots) != 0).long() for name, group in env.spec.groups.items()}
    counted = {name: value == 0 for name, value in who.items()}
    player = seated([player, others], who)
    return watch(env, player, seeds, limit=limit, after_step=after_step, counted=counted)


def _turns(env: DenseEnv, slots: int) -> Tensor:
    """0 for one agent in every world, which is in the next slot in the next world."""
    worlds = torch.arange(env.num_worlds, device=env.device)[:, None]
    return (torch.arange(slots, device=env.device) - worlds) % slots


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
    for _ in range(limit):
        step = env.step(player(ready))
        after_step()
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
    terms: dict[str, dict[str, float]] = {}
    for name, group in env.spec.groups.items():
        means = cast("list[float]", (earned[name] / max(1, len(returns[name]))).tolist())
        terms[name] = dict(zip(group.reward_terms, means, strict=True))
    return Played(returns, lengths, terms, failed, int(open_worlds.sum()), scores, seats)
