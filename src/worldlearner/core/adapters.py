"""Other ways to use a dense environment."""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from .dense import DenseEnv, Ready, Step
from .events import Decision, Events, Life, Refusal, Reply, Resolution, Result
from .spec import EMPTY, Continuous, EnvSpec, Tensors, illegal, places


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

    Time is counted in ticks. A tick happens once every waiting agent has given a legal action, so
    there are no deadlines, and `advance` returns early when somebody has not answered.
    """

    def __init__(self, env: DenseEnv) -> None:
        self.env = env
        self._ready: Mapping[str, Ready] = {}
        self._waiting: dict[int, _Seat] = {}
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
        asked_again: list[Decision] = []
        resolutions: list[Resolution] = []
        refusals: list[Refusal] = []
        for reply in replies:
            seat = self._waiting.pop(reply.request, None)
            if seat is None:
                known = 0 <= reply.request < self._next_request
                refusals.append(
                    Refusal(reply.request, "already answered" if known else "no such request")
                )
                continue
            problem = self._problem_with(seat, reply.action)
            if problem is None:
                self._given[seat] = reply.action
                resolutions.append(Resolution(reply.request, "applied", self._time))
            else:
                resolutions.append(Resolution(reply.request, "rejected", self._time, problem))
                asked_again.append(self._ask(seat))
        if self._waiting or self._time + 1 > until:
            return Events(self._time, asked_again, resolutions, refusals)

        step = self.env.step(self._joint_action())
        self._time += 1
        before = {name: ready.occupant for name, ready in self._ready.items()}
        results, exited = self._results(step)
        self._ready = _kept(step.ready)
        self._given = {}
        born = self._born(before)
        return Events(
            self._time, self._ask_all(), resolutions, refusals, results, born=born, exited=exited
        )

    def close(self) -> None:
        self.env.close()

    def _ask(self, seat: _Seat) -> Decision:
        world, group, slot = seat
        ready = self._ready[group]
        request = self._next_request
        self._next_request += 1
        self._waiting[request] = seat
        observation = {name: value[world, slot] for name, value in ready.observation.items()}
        occupant = int(ready.occupant[world, slot])
        return Decision(request, world, group, occupant, self._time, None, observation)

    def _ask_all(self) -> list[Decision]:
        return [
            self._ask((world, group, slot))
            for group, ready in self._ready.items()
            for world, slot in places(ready.active)
        ]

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
        joint: dict[str, dict[str, Tensor]] = {}
        for group, spec in self.spec.groups.items():
            shape = self._ready[group].occupant.shape
            joint[group] = {
                name: torch.zeros((*shape, space.size), device=self.env.device)
                if isinstance(space, Continuous)
                else torch.zeros(shape, dtype=torch.int64, device=self.env.device)
                for name, space in spec.action.items()
            }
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
