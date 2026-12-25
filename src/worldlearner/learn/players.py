"""Ways to choose actions for whole worlds, so that anybody can play against anybody."""

import copy
from collections.abc import Callable, Mapping, Sequence

import torch
from torch import Tensor

from worldlearner.core import DenseEnv, HasScripted, Ready, Tensors

from .policy import ActorCritic

type Player = Callable[[Mapping[str, Ready]], Mapping[str, Tensors]]
"""Says what it would do in every slot of every world."""


def learned(
    env: DenseEnv, policies: Mapping[str, ActorCritic], random: torch.Generator | None
) -> Player:
    """Follows policies. Without `random`, it always takes the most likely action."""

    def act(ready: Mapping[str, Ready]) -> Mapping[str, Tensors]:
        actions: dict[str, Tensors] = {}
        for name, now in ready.items():
            policy = policies[name]
            device = next(policy.parameters()).device
            seen = {k: v.to(device) for k, v in now.observation.items()}
            mask = {k: v.to(device) for k, v in (now.action_mask or {}).items()}
            chosen = policy.to_env(policy.act(seen, mask, random).action)
            actions[name] = {k: v.to(env.device) for k, v in chosen.items()}
        return actions

    return act


def aimless(env: DenseEnv, policies: Mapping[str, ActorCritic], random: torch.Generator) -> Player:
    """Acts at random, in the way that these policies would if they knew nothing."""
    blank = {name: copy.deepcopy(policy) for name, policy in policies.items()}
    for policy in blank.values():
        policy.forget()
    return learned(env, blank, random)


def scripted(env: DenseEnv, name: str) -> Player:
    """A player that comes with the world."""
    if not isinstance(env, HasScripted) or name not in env.spec.scripted:
        known = ", ".join(env.spec.scripted) or "none"
        raise LookupError(f"{env.spec.name} has no scripted player {name}, only {known}")
    return lambda _: env.play_as(name)


def seated(players: Sequence[Player], who: Mapping[str, Tensor]) -> Player:
    """Different players at once. `who` holds the index of the player in each slot, by group."""

    def act(ready: Mapping[str, Ready]) -> Mapping[str, Tensors]:
        actions = {name: dict(parts) for name, parts in players[0](ready).items()}
        for index, player in enumerate(players[1:], 1):
            for name, parts in player(ready).items():
                here = who[name] == index
                for part, value in parts.items():
                    mine = here.view(*here.shape, *[1] * (value.dim() - 2))
                    actions[name][part] = value.where(mine, actions[name][part])
        return actions

    return act
