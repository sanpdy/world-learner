"""Other ways to use a dense environment."""

from collections.abc import Mapping, Sequence
from typing import NamedTuple, cast

import torch
from torch import Tensor

from .dense import DenseEnv, Ready, Step
from .events import Decision, Events, Life, Refusal, Reply, Resolution, Result
from .spec import EMPTY, Continuous, Discrete, EnvSpec, Tensors, illegal, places


class SingleStep(NamedTuple):
    observation: Tensors
    reward: Tensor
    terminated: Tensor
    truncated: Tensor
    successor: Tensors


class SingleAgent:
    """Hides groups and slots for an environment with one agent per world."""

    def __init__(self, env: DenseEnv) -> None:
        if len(env.spec.groups) != 1 or next(iter(env.spec.groups.values())).slots != 1:
            raise ValueError(f"{env.spec.name} has more than one agent per world")
        self.env = env
        self._group = next(iter(env.spec.groups))

    def reset(self, seeds: Tensor) -> Tensors:
        return _only_slot(self.env.reset(seeds)[self._group].observation)

    def step(self, action: Tensors) -> SingleStep:
        step = self.env.step({self._group: {k: v.unsqueeze(1) for k, v in action.items()}})
        outcome = step.outcome[self._group]
        return SingleStep(
            _only_slot(step.ready[self._group].observation),
            outcome.reward[:, 0],
            outcome.terminated[:, 0],
            outcome.truncated[:, 0],
            _only_slot(outcome.successor),
        )


def _only_slot(tensors: Tensors) -> Tensors:
    return {name: tensor[:, 0] for name, tensor in tensors.items()}


type _Seat = tuple[int, str, int]  # world, group, slot


class DenseAsEvents:
    """Runs a dense environment in event form.

    Time is counted in ticks, and `advance` goes on by one at most. Without `patience`, a tick
    happens once every waiting agent has given a legal action, so there are no deadlines.

    With it, the world does not wait. Agents that are still thinking do nothing, which is the first
    option of each discrete part and 0 in continuous ones, and the first option must always be
    allowed. An answer counts from the next tick on, if it is still legal then. Whoever has not
    answered after `patience` ticks is asked again, about what is there now.
    """

    def __init__(self, env: DenseEnv, patience: int | None = None) -> None:
        if patience is not None and patience < 0:
            raise ValueError("patience cannot be negative")
        self.env, self.patience = env, patience
        self._ready: Mapping[str, Ready] = {}
        self._waiting: dict[int, tuple[_Seat, float | None]] = {}
        """Who was asked, and until when they can answer."""
        self._given: dict[_Seat, Tensors] = {}
        self._next_request = 0
        self._time = 0.0

    @property
    def spec(self) -> EnvSpec:
        return self.env.spec

    def reset(self, seeds: Sequence[int]) -> Events:
        self._waiting, self._given, self._next_request, self._time = {}, {}, 0, 0.0
        ready = self.env.reset(torch.tensor(seeds, dtype=torch.int64, device=self.env.device))
        nobody = {name: torch.full_like(r.occupant, EMPTY) for name, r in ready.items()}
        self._ready = _kept(ready)
        return Events(0.0, decisions=self._ask_all(), born=self._born(nobody))

    def advance(self, replies: Sequence[Reply], until: float) -> Events:
        again: list[_Seat] = []
        resolutions: list[Resolution] = []
        refusals: list[Refusal] = []
        for reply in replies:
            if reply.request not in self._waiting:
                known = 0 <= reply.request < self._next_request
                refusals.append(
                    Refusal(reply.request, "already ended" if known else "no such request")
                )
                continue
            seat, _ = self._waiting.pop(reply.request)
            problem = self._problem_with(seat, reply.action)
            if problem is None:
                self._given[seat] = reply.action
                resolutions.append(Resolution(reply.request, "applied", self._time))
            else:
                resolutions.append(Resolution(reply.request, "rejected", self._time, problem))
                again.append(seat)
        blocked = self.patience is None and bool(self._waiting or again)
        if blocked or self._time + 1 > until:
            return Events(self._time, [self._ask(seat) for seat in again], resolutions, refusals)

        step = self.env.step(self._joint_action())
        self._time += 1
        before = {name: ready.occupant for name, ready in self._ready.items()}
        results, exited = self._results(step)
        self._ready = _kept(step.ready)
        self._given = {}
        resolutions += self._give_up(before)
        born = self._born(before)
        return Events(
            self._time,
            self._ask_all(),
            resolutions,
            refusals,
            results,
            born=born,
            exited=exited,
        )

    def close(self) -> None:
        self.env.close()

    def _ask(self, seat: _Seat) -> Decision:
        world, group, slot = seat
        ready = self._ready[group]
        request = self._next_request
        self._next_request += 1
        deadline = None if self.patience is None else self._time + self.patience
        self._waiting[request] = seat, deadline
        masks = ready.action_mask
        allowed = None if masks is None else {k: v[world, slot] for k, v in masks.items()}
        observation = {name: value[world, slot] for name, value in ready.observation.items()}
        occupant = int(ready.occupant[world, slot])
        return Decision(request, world, group, occupant, self._time, deadline, observation, allowed)

    def _ask_all(self) -> list[Decision]:
        asked = {seat for seat, _ in self._waiting.values()}
        return [
            self._ask((world, group, slot))
            for group, ready in self._ready.items()
            for world, slot in places(ready.active)
            if (world, group, slot) not in asked
        ]

    def _give_up(self, before: Mapping[str, Tensor]) -> list[Resolution]:
        """End the requests that nobody can answer any more. `before` says who was where."""
        ended: list[Resolution] = []
        for request, ((world, group, slot), deadline) in list(self._waiting.items()):
            now, at = self._ready[group], (world, slot)
            if now.occupant[at] != before[group][at]:
                reason = "the agent left"
            elif not now.active[at]:
                reason = "it is not this agent's turn any more"
            elif deadline is not None and self._time > deadline:
                reason = "no answer in time"
            else:
                continue
            del self._waiting[request]
            ended.append(Resolution(request, "cancelled", self._time, reason))
        return ended

    def _problem_with(self, seat: _Seat, action: Tensors) -> str | None:
        world, group, slot = seat
        problem = illegal(action, self.spec.groups[group])
        masks = self._ready[group].action_mask
        if problem or masks is None:
            return problem
        for name, mask in masks.items():
            if not bool(mask[world, slot, int(action[name])]):
                return f"{name}: option {int(action[name])} is not allowed now"
        return None

    def _joint_action(self) -> dict[str, dict[str, Tensor]]:
        """What everybody does now. Those who have not answered do nothing."""
        joint: dict[str, dict[str, Tensor]] = {}
        for group, spec in self.spec.groups.items():
            shape = self._ready[group].occupant.shape
            joint[group] = {
                name: torch.zeros((*shape, space.size), device=self.env.device)
                if isinstance(space, Continuous)
                else torch.zeros(shape, dtype=torch.int64, device=self.env.device)
                for name, space in spec.action.items()
            }
            masks = self._ready[group].action_mask or {}
            for name, mask in masks.items():
                if self.patience is not None and not mask[self._ready[group].active][:, 0].all():
                    first = cast("Discrete", spec.action[name]).options[0]
                    raise ValueError(
                        f"{group}: {name} is {first!r} while an agent is thinking, so it must "
                        "always be allowed"
                    )
        for (world, group, slot), action in self._given.items():
            for name, value in action.items():
                joint[group][name][world, slot] = value
        return joint

    def _results(self, step: Step) -> tuple[list[Result], list[Life]]:
        results: list[Result] = []
        exited: list[Life] = []
        for group, outcome in step.outcome.items():
            present = self._ready[group].occupant != EMPTY
            for world, slot in places(present):
                at = world, slot
                ending = (
                    "terminated"
                    if bool(outcome.terminated[at])
                    else "truncated"
                    if bool(outcome.truncated[at])
                    else None
                )
                who = int(outcome.occupant[at])
                results.append(Result(world, group, who, float(outcome.reward[at]), 1.0, ending))
                if ending:
                    exited.append(Life(world, group, who, self._time))
        return results, exited

    def _born(self, before: Mapping[str, Tensor]) -> list[Life]:
        return [
            Life(world, group, int(ready.occupant[world, slot]), self._time)
            for group, ready in self._ready.items()
            for world, slot in places((ready.occupant != EMPTY) & (ready.occupant != before[group]))
        ]


def _kept(ready: Mapping[str, Ready]) -> dict[str, Ready]:
    """Copy what the next step may overwrite."""
    return {
        group: Ready(
            {name: value.clone() for name, value in r.observation.items()},
            r.active.clone(),
            r.occupant.clone(),
            r.is_first.clone(),
            None if r.action_mask is None else {k: v.clone() for k, v in r.action_mask.items()},
        )
        for group, r in ready.items()
    }
