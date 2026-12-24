"""The conformance suite must accept correct worlds and name the fault in broken ones."""

import dataclasses
from collections.abc import Callable, Mapping, Sequence

import pytest
import torch
from small_worlds import Camp, Ledge
from torch import Tensor

from worldlearner.core import (
    DenseAsEvents,
    Discrete,
    EnvSpec,
    Events,
    Field,
    GroupSpec,
    Outcome,
    Ready,
    Reply,
    Resolution,
    SingleAgent,
    Step,
    Tensors,
    check_dense,
    check_events,
)

type Break = Callable[[Step], Step]


def in_outcome(**changes: Callable[[Step], object]) -> Break:
    def broken(step: Step) -> Step:
        new = step.outcome["walker"]._replace(**{k: f(step) for k, f in changes.items()})
        return step._replace(outcome={"walker": new})

    return broken


def in_ready(**changes: Callable[[Step], object]) -> Break:
    def broken(step: Step) -> Step:
        new = step.ready["walker"]._replace(**{k: f(step) for k, f in changes.items()})
        return step._replace(ready={"walker": new})

    return broken


class Broken(Ledge):
    def __init__(self, worlds: int, fault: Break) -> None:
        super().__init__(worlds)
        self.fault = fault

    def step(self, actions: Mapping[str, Tensors]) -> Step:
        return self.fault(super().step(actions))


def zeros(value: Tensor) -> Tensor:
    return torch.zeros_like(value)


FAULTS: dict[str, tuple[Break, str]] = {
    "successor read after the reset": (
        in_outcome(successor=lambda s: s.ready["walker"].observation),
        "read after the reset",
    ),
    "successor from the wrong tick": (
        in_outcome(
            successor=lambda s: {
                "place": s.outcome["walker"].successor["place"].flip(1),
                "points": s.outcome["walker"].successor["points"],
            }
        ),
        "though nobody was replaced",
    ),
    "refilled slot keeps its occupant": (
        in_ready(
            occupant=lambda s: s.outcome["walker"].occupant.where(
                ~s.world_ended[:, None], s.ready["walker"].occupant
            )
        ),
        "the old one's identity",
    ),
    "world end not reported": (
        lambda s: s._replace(world_ended=zeros(s.world_ended)),
        "started again without ending",
    ),
    "agent left without an ending": (
        in_outcome(truncated=lambda s: zeros(s.outcome["walker"].truncated)),
        "this agent has no ending",
    ),
    "new agent not marked as first": (
        in_ready(is_first=lambda s: zeros(s.ready["walker"].is_first)),
        "not set for a new agent",
    ),
    "reward terms do not add up": (
        in_outcome(reward=lambda s: s.outcome["walker"].reward + 1),
        "do not add up",
    ),
    "no legal action": (
        in_ready(action_mask=lambda s: {"walk": torch.zeros(8, 2, 3, dtype=torch.bool)}),
        "no legal option",
    ),
    "wrong shape": (lambda s: s._replace(world_ended=s.world_ended[:, None]), "expected shape"),
    "simulator error": (
        lambda s: s._replace(world_error=s.world_error + 1),
        "the simulator reported an error",
    ),
}


def test_a_correct_dense_world_passes_and_every_situation_came_up() -> None:
    report = check_dense(Ledge)
    assert report.ok, "\n".join(map(str, report.problems))
    for situation in ("world endings", "agent endings", "truncations", "refilled slots"):
        assert report.seen[situation] > 0, situation


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_correct_dense_world_passes_on_the_gpu() -> None:
    report = check_dense(lambda worlds: Ledge(worlds, "cuda"), ticks=100)
    assert report.ok, "\n".join(map(str, report.problems))


@pytest.mark.parametrize("name", FAULTS)
def test_a_dense_fault_is_named(name: str) -> None:
    fault, expected = FAULTS[name]
    report = check_dense(lambda worlds: Broken(worlds, fault), ticks=120)
    assert any(expected in p.message for p in report.problems), report.problems


def test_worlds_that_affect_each_other_are_caught() -> None:
    class Leaky(Ledge):
        def reset(self, seeds: Tensor) -> Mapping[str, Ready]:
            return super().reset(seeds + self.num_worlds)

    problems = check_dense(Leaky, ticks=20).problems
    assert [p for p in problems if "fewer worlds" in p.message]
    assert not [p for p in problems if "second run" in p.message]


def test_a_correct_event_world_passes_and_every_situation_came_up() -> None:
    report = check_events(Camp)
    assert report.ok, "\n".join(map(str, report.problems))
    situations = ("births", "exits", "applied", "rejected", "cancelled")
    for situation in (*situations, "late replies", "repeated replies", "missing replies"):
        assert report.seen[situation] > 0, situation


class BrokenCamp(Camp):
    def __init__(self, fault: Callable[[Events], Events]) -> None:
        super().__init__()
        self.fault = fault

    def advance(self, replies: Sequence[Reply], until: float) -> Events:
        return self.fault(super().advance(replies, until))


def applied_when_late(events: Events) -> Events:
    late = [
        Resolution(r.request, "applied", r.time + 1) if r.status == "cancelled" else r
        for r in events.resolutions
    ]
    return dataclasses.replace(events, resolutions=late)


EVENT_FAULTS: dict[str, tuple[Callable[[Events], Events], str]] = {
    "two resolutions for one request": (
        lambda e: dataclasses.replace(e, resolutions=[*e.resolutions, *e.resolutions]),
        "ended twice",
    ),
    "late action applied": (applied_when_late, "after its deadline"),
    "request never resolved": (
        lambda e: dataclasses.replace(
            e, resolutions=[r for r in e.resolutions if r.status != "cancelled"]
        ),
        "still open after its deadline",
    ),
    "no last reward for the dead": (
        lambda e: dataclasses.replace(e, results=[r for r in e.results if not r.ending]),
        "without a final result",
    ),
    "repeated reply ignored in silence": (
        lambda e: dataclasses.replace(e, refusals=[]),
        "not refused exactly once",
    ),
}


@pytest.mark.parametrize("name", EVENT_FAULTS)
def test_an_event_fault_is_named(name: str) -> None:
    fault, expected = EVENT_FAULTS[name]
    report = check_events(lambda: BrokenCamp(fault))
    assert any(expected in p.message for p in report.problems), report.problems


def test_the_same_world_passes_in_event_form() -> None:
    report = check_events(lambda: DenseAsEvents(Ledge(2)), seeds=(0, 1), rounds=400)
    assert report.ok, "\n".join(map(str, report.problems))
    for situation in ("births", "exits", "applied", "rejected", "repeated replies"):
        assert report.seen[situation] > 0, situation


def test_both_forms_give_the_same_rewards() -> None:
    choices = torch.randint(0, 3, (60, 2), generator=torch.Generator().manual_seed(4))
    dense, events = Ledge(1), DenseAsEvents(Ledge(1))
    ready, now = dense.reset(torch.tensor([5])), events.reset([5])
    for tick, row in enumerate(choices):
        mask = (ready["walker"].action_mask or {})["walk"][0]
        walk = row.where(mask[torch.arange(2), row], 1)
        step = dense.step({"walker": {"walk": walk[None]}})
        replies = [
            Reply(d.request, {"walk": choice})
            for d, choice in zip(now.decisions, walk, strict=True)
        ]
        now = events.advance(replies, tick + 1)
        ready = step.ready
        assert [r.reward for r in now.results] == step.outcome["walker"].reward[0].tolist()


class Counter(Ledge):
    """One agent that counts to its limit."""

    def __init__(self, worlds: int) -> None:
        super().__init__(worlds)
        agent = GroupSpec(1, {"n": Field((1,))}, {"add": Discrete(("no", "yes"))})
        self.spec = EnvSpec("counter", {"agent": agent}, max_ticks=5, determinism=2)

    def reset(self, seeds: Tensor) -> Mapping[str, Ready]:
        self.n = torch.zeros(self.num_worlds, 1, 1)
        self.t, self.who = 0, 0
        return {"agent": self._now(True)}

    def _now(self, first: bool) -> Ready:
        one = torch.ones(self.num_worlds, 1, dtype=torch.bool)
        return Ready({"n": self.n.clone()}, one, one * self.who, one * first)

    def step(self, actions: Mapping[str, Tensors]) -> Step:
        self.n = self.n + actions["agent"]["add"][..., None]
        self.t += 1
        over = self.t == 5
        one = torch.ones(self.num_worlds, 1, dtype=torch.bool)
        reward = actions["agent"]["add"].float()
        outcome = Outcome(
            one * self.who, reward, reward[..., None], one & False, one & over, {"n": self.n}, one
        )
        if over:
            self.n, self.t, self.who = torch.zeros_like(self.n), 0, self.who + 1
        world = one[:, 0]
        ticks = torch.full((self.num_worlds,), self.t)
        return Step({"agent": outcome}, {"agent": self._now(over)}, world & over, ticks * 0, ticks)


def test_the_single_agent_helper_hides_slots() -> None:
    assert check_dense(Counter).ok
    env = SingleAgent(Counter(3))
    assert env.reset(torch.arange(3))["n"].shape == (3, 1)
    last = [env.step({"add": torch.tensor([0, 1, 1])}) for _ in range(5)][-1]
    assert last.reward.tolist() == [0, 1, 1]
    assert last.truncated.all() and not last.terminated.any()
    assert last.successor["n"][:, 0].tolist() == [0, 5, 5]
    assert last.observation["n"][:, 0].tolist() == [0, 0, 0]


def test_the_single_agent_helper_refuses_two_agents() -> None:
    with pytest.raises(ValueError, match="more than one agent"):
        SingleAgent(Ledge(1))
