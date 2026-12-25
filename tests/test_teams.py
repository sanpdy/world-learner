"""Rivals in teams: within one group, across groups, and with sides that differ."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from worldlearner.core import (
    Discrete,
    EnvSpec,
    Field,
    GroupSpec,
    Step,
    Tensors,
    environment,
    seeds,
)
from worldlearner.kit.ticks import Body, Dice, Happened, TickWorld
from worldlearner.learn import (
    Opponents,
    PPOConfig,
    learned,
    make_policies,
    play,
    policies_by_group,
)
from worldlearner.learn.collector import Collector
from worldlearner.learn.policy import ActorCritic
from worldlearner.runs import launch
from worldlearner.scene import Kind, SceneDescription, Shape

ROPE = {
    # Two pullers on each side, and a captain each, who has the slot of the side's number.
    "teams": {"puller": (4, (0, 1, 1, 0)), "captain": (2, ())},
    # Three against one.
    "uneven": {"hider": (3, (0, 0, 0)), "seeker": (1, (1,))},
}
TICKS = 6


@dataclass
class State:
    pulled: Tensor


class Rope(TickWorld[State]):
    """Everybody pulls or rests. The side that pulled more, for its size, wins."""

    def __init__(self, worlds: int, kind: str) -> None:
        groups = {
            name: GroupSpec(
                slots=slots,
                observation={"side": Field((1,), low=0, high=1)},
                action={"arm": Discrete(("rest", "pull"))},
                reward_terms=("won",),
                rivals="won",
                sides=sides,
            )
            for name, (slots, sides) in ROPE[kind].items()
        }
        kinds = tuple(Kind(name, (Shape("sphere", (0.1,)),)) for name in groups)
        scene = SceneDescription(2, 0.1, (0, 0, 0), (1, 1, 1), kinds)

        def lazy(s: State, dice: Dice) -> Mapping[str, Tensors]:
            return self.all_do(0)

        def strong(s: State, dice: Dice) -> Mapping[str, Tensors]:
            return self.all_do(1)

        players = {"lazy": lazy, "strong": strong}
        super().__init__(worlds, groups, scene, max_ticks=TICKS + 1, scripted=players)

    def side(self, name: str) -> Tensor:
        return torch.tensor(self.spec.groups[name].side)

    def start(self, dice: Dice) -> State:
        return State(torch.zeros(self.num_worlds, 2))

    def tick(self, s: State, act: Mapping[str, Tensors], dice: Dice) -> Happened:
        for name, parts in act.items():
            for number in (0, 1):
                here = self.side(name) == number
                size = sum((self.side(k) == number).sum() for k in act)
                more = (parts["arm"] * here).sum(1) / size
                s.pulled = s.pulled + more[:, None] * (torch.arange(2) == number)
        over = self.ticks + 1 >= TICKS
        ahead = (s.pulled[:, 0] - s.pulled[:, 1]).sign()
        won = {
            name: {"won": (ahead[:, None] * (1 - 2 * self.side(name))) * over[:, None]}
            for name in act
        }
        return Happened(reward=won, over=over)

    def see(self, s: State) -> Mapping[str, Tensors]:
        return {
            name: {"side": self.side(name).float().expand(self.num_worlds, -1)[..., None]}
            for name in self.spec.groups
        }

    def all_do(self, arm: int) -> Mapping[str, Tensors]:
        return {
            name: {"arm": torch.full((self.num_worlds, group.slots), arm)}
            for name, group in self.spec.groups.items()
        }

    def draw(self, s: State, world: int) -> Sequence[Body]:
        return []


@environment
def rope(worlds: int, kind: str = "teams") -> Rope:
    return Rope(worlds, kind)


def players(env: Rope, arm: int | None = None) -> dict[str, ActorCritic]:
    """Policies that always do the same, or choose at random."""
    policies = policies_by_group(make_policies(env.spec, PPOConfig(hidden=(8,))))
    for policy in policies.values():
        policy.forget()
        if arm is not None:
            with torch.no_grad():
                policy.actor[-1].get_parameter("bias")[arm] = 50.0
    return policies


@pytest.mark.parametrize("kind", ["teams", "uneven"])
def test_a_whole_side_plays_and_is_counted(kind: str) -> None:
    env = Rope(4, kind)
    starts = seeds(0, "x", 2).repeat_interleave(2)
    lazy = learned(env, players(env, 0), None)
    played = play(env, players(env, 1), starts, others=lazy)
    for name, group in env.spec.groups.items():
        expected = [(w, s) for w in range(4) for s in range(group.slots) if group.side[s] == w % 2]
        assert played.seats[name] == expected
        assert played.scores[name] == [1.0] * len(expected)
    assert launch.team_scores(env.spec, played) == {(w, w % 2): 1.0 for w in range(4)}


@pytest.mark.parametrize("kind", ["teams", "uneven"])
@pytest.mark.parametrize("opponents", [Opponents(past=2, share=0.5), Opponents(0, ("strong",))])
def test_a_side_learns_against_a_whole_other_side(kind: str, opponents: Opponents) -> None:
    env = Rope(16, kind)
    policies = players(env, 1)  # the version that is remembered pulls
    weights = {name: torch.ones(1) for name in policies}
    random = torch.Generator().manual_seed(0)
    done: list[Mapping[str, Tensors]] = []
    step = env.step

    def watched(actions: Mapping[str, Tensors]) -> Step:
        done.append({k: {"arm": v["arm"].clone()} for k, v in actions.items()})
        return step(actions)

    env.step = watched  # pyright: ignore[reportAttributeAccessIssue]
    play_on = Collector(env, policies, weights, 24, seeds(0, "x", 16), random, opponents)
    for policy in policies.values():  # and the one that learns has given up
        policy.actor[-1].get_parameter("bias").data[:] = torch.tensor([50.0, 0.0])
    kept = play_on.collect()

    sides = torch.zeros(24, 8, 2, dtype=torch.bool)
    for name, group in env.spec.groups.items():
        side, acted = torch.tensor(group.side), kept[name].acted
        assert acted[:, 8:].all()  # where the learner plays itself
        arm = torch.stack([d[name]["arm"] for d in done])
        assert (arm[acted] == 0).all()
        assert (arm[~acted] == 1).all()
        for number in (0, 1):
            here = acted[:, :8, side == number]
            if here.shape[-1]:
                assert (here.all(-1) == here.any(-1)).all()  # all of a side, or nobody
                if name == next(iter(env.spec.groups)):
                    sides[..., number] = here.all(-1)
                elif kind == "teams":
                    assert (sides[..., number] == here.all(-1)).all()
    assert any(k.acted[:, :8].any() for k in kept.values())
    assert any((~k.acted[:, :8]).any() for k in kept.values())


def test_what_opponents_know_comes_back(tmp_path: Path) -> None:
    def collector(arm: int) -> Collector:
        env = Rope(4, "teams")
        policies = players(env, arm)
        weights = {name: torch.ones(1) for name in policies}
        random = torch.Generator().manual_seed(0)
        return Collector(env, policies, weights, 6, seeds(0, "x", 4), random, Opponents(past=2))

    before, after = collector(1).opposition, collector(0).opposition
    assert before is not None and after is not None
    saved = before.saved()
    assert {name.split("/")[0] for name in saved} == {"opponent.puller", "opponent.captain"}
    after.restore(saved)
    assert all((after.saved()[name] == value).all() for name, value in saved.items())


@pytest.mark.parametrize("kind", ["teams", "uneven"])
def test_teams_are_trained_measured_and_rated(tmp_path: Path, kind: str) -> None:
    config: dict[str, Any] = {
        "environment": {"name": "test_teams:rope", "worlds": 32, "settings": {"kind": kind}},
        "steps": 40_000,
        "checkpoint_every": 20_000,
        "sample_ticks": 0,
        "opponents": {"past": 4, "share": 0.5, "every": 5000},
        "ppo": {"ticks": 24, "epochs": 4, "batches": 2, "hidden": [8], "rate": 0.01},
    }
    run = launch.new(tmp_path, "rope", config, seed=0)
    assert launch.train(run) == "finished"
    assert (run.world or {})["sides"] == 2
    first = next(iter(ROPE[kind]))
    assert run.metrics()[-1].values[f"{first}/score_against_lazy"] == 1

    last = run.checkpoints()[-1]
    result = launch.evaluate(run, last, episodes=10, against="random")
    assert launch.summary(result)[first]["score"] > 0.9
    table = launch.rate(run, games=20, versions=2)
    rating = {player["name"]: player["rating"] for player in table["players"]}
    assert rating["lazy"] < rating["random"] < rating["strong"]
    assert rating[f"rope at {last.step:,}"] > rating["random"] + 100


def test_who_was_out_early_does_not_decide_a_match() -> None:
    env = Rope(1, "teams")
    played = play(env, players(env, 0), seeds(0, "x", 1))
    # On side 0 one was out before it was won, and on side 1 everybody saw it lost.
    played = played._replace(
        seats={"puller": [(0, 0), (0, 3), (0, 1)], "captain": [(0, 0), (0, 1)]},
        scores={"puller": [0.5, 1.0, 0.0], "captain": [0.5, 0.0]},
    )
    assert launch.team_scores(env.spec, played) == {(0, 0): 1.0, (0, 1): 0.0}


def test_sides_that_make_no_sense_are_refused() -> None:
    def group(slots: int, *sides: int, rivals: str = "won") -> GroupSpec:
        return GroupSpec(slots, {}, {}, ("won",), rivals, sides)

    with pytest.raises(ValueError, match="each of the 2 slots"):
        group(2, 0, 1, 1)
    with pytest.raises(ValueError, match="sides are for rivals"):
        group(2, 0, 1, rivals="")
    with pytest.raises(ValueError, match="two sides or more"):
        EnvSpec("x", {"cat": group(1), "mouse": group(1)})  # both would be on side 0
    with pytest.raises(ValueError, match="two sides or more"):
        EnvSpec("x", {"cat": group(2, 0, 2)})
    assert EnvSpec("x", {"cat": group(1, 0), "mouse": group(1, 1)}).sides == 2
