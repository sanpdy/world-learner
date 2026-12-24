"""Measuring a policy without teaching it."""

import copy
from collections.abc import Callable, Mapping
from typing import NamedTuple, cast

import torch
from torch import Tensor

from worldlearner.core import DenseEnv, Tensors

from .policy import ActorCritic


class Played(NamedTuple):
    returns: dict[str, list[float]]
    """For each group, the reward each agent earned, as the world pays it."""
    lengths: dict[str, list[int]]
    terms: dict[str, dict[str, float]]
    """For each group, what an agent earned on average from each reward term."""
    failed_worlds: int
    unfinished_worlds: int


@torch.no_grad()
def play(
    env: DenseEnv,
    policies: Mapping[str, ActorCritic],
    seeds: Tensor,
    *,
    random: torch.Generator | None = None,
    limit: int = 100_000,
    after_step: Callable[[], None] = lambda: None,
    others: torch.Generator | None = None,
) -> Played:
    """Play one episode in every world, and count every agent that took part.

    Exactly one episode each, because stopping after a number of episodes would favour short ones.
    Without `random` the policies always choose the most likely action.
    With `others`, only one agent of each group follows its policy, in every world another slot. The
    rest act at random and are not counted.
    `after_step` is called after the reset and after every step, for example to record the scene.
    """
    device = next(iter(next(iter(policies.values())).parameters())).device
    aimless = {name: copy.deepcopy(policy) for name, policy in policies.items()} if others else {}
    for policy in aimless.values():
        policy.forget()
    ready = env.reset(seeds.to(env.device))
    after_step()
    chosen = {
        name: torch.arange(env.num_worlds, device=env.device)[:, None] % group.slots
        == torch.arange(group.slots, device=env.device)
        for name, group in env.spec.groups.items()
    }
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
    for _ in range(limit):
        actions: dict[str, Tensors] = {}
        for name, now in ready.items():
            seen = {k: v.to(device) for k, v in now.observation.items()}
            mask = {k: v.to(device) for k, v in (now.action_mask or {}).items()}
            sent = policies[name].to_env(policies[name].act(seen, mask, random).action)
            if others:
                rest = aimless[name].to_env(aimless[name].act(seen, mask, others).action)
                for part, value in sent.items():
                    mine = chosen[name].view(*chosen[name].shape, *[1] * (value.dim() - 2))
                    sent[part] = value.where(mine.to(device), rest[part])
            actions[name] = {k: v.to(env.device) for k, v in sent.items()}
        step = env.step(actions)
        after_step()
        ready = step.ready
        error = (step.world_error != 0) & open_worlds
        failed += int(error.sum())
        for name, out in step.outcome.items():
            counted = open_worlds[:, None] & (out.occupant >= 0)
            if others:
                counted = counted & chosen[name]
            reward[name] += out.reward.where(counted, 0)
            ticks[name] += counted
            parts[name] += out.reward_terms.where(counted[..., None], 0)
            ended = (out.terminated | out.truncated) & counted
            over = ended & ~error[:, None]
            returns[name] += reward[name][over].tolist()
            lengths[name] += ticks[name][over].tolist()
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
    return Played(returns, lengths, terms, failed, int(open_worlds.sum()))
