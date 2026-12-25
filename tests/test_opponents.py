"""Playing against others: who is learned from, who plays whom, and how strong they are."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor

from worldlearner.core import GroupSpec, Tensors, forget, make, seeds
from worldlearner.kit import templates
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
from worldlearner.runs import Run, launch, presets

NOTHING, GUARD = 0, 5


@pytest.fixture
def place(tmp_path: Path) -> Path:
    templates.copy("duel", tmp_path / "duel")
    forget("duel")
    return tmp_path


class Watched:
    """Passes everything on to an environment, and remembers what was done and what was asked."""

    def __init__(self, env: Any) -> None:
        self.env, self.done, self.scripted = env, list[Tensor](), list[Tensor]()
        self.spec, self.num_worlds, self.device = env.spec, env.num_worlds, env.device
        self.reset, self.close = env.reset, env.close

    def play_as(self, name: str) -> Mapping[str, Tensors]:
        action = self.env.play_as(name)
        self.scripted.append(action["fighter"]["hands"].clone())
        return action

    def step(self, actions: Mapping[str, Tensors]) -> Any:
        self.done.append(actions["fighter"]["hands"].clone())
        return self.env.step(actions)


def collector(place: Path, worlds: int, opponents: Opponents) -> tuple[Watched, Collector]:
    env = Watched(make("duel", worlds, {"device": "cpu", "seconds": 1}, place))
    policies = policies_by_group(make_policies(env.spec, PPOConfig(hidden=(8,))))
    weights = {"fighter": torch.ones(2)}
    random = torch.Generator().manual_seed(0)
    starts = seeds(0, "x", worlds)
    return env, Collector(env, policies, weights, 70, starts, random, opponents)


def always(policy: ActorCritic, hands: int) -> None:
    """Make a policy choose the same all the time, wherever that is legal."""
    policy.forget()
    with torch.no_grad():
        policy.actor[-1].get_parameter("bias")[4 + hands] = 50.0


def options(chosen: Tensor) -> set[int]:
    return set(cast("list[int]", chosen.unique().tolist()))


def test_only_the_learner_is_learned_from(place: Path) -> None:
    env, play_on = collector(place, 8, Opponents(scripted=("brawler",), share=0.5))
    always(play_on.policies["fighter"], GUARD)
    kept = play_on.collect()["fighter"]
    # One seat where somebody else plays, and both where the learner plays itself.
    assert (kept.acted[:, :4].sum(-1) == 1).all()
    assert kept.acted[:, 4:].all()
    # Both seats get their turn, and nobody changes seats during a fight, which lasts 30 ticks.
    mine = kept.acted[:, :4, 0]
    assert 0 < mine.float().mean() < 1
    changes = (mine[1:] != mine[:-1]).any(1).nonzero()[:, 0] + 1
    assert options(changes) <= {30, 60}
    # The world got what the scripted player wanted, and only where it sits.
    done, wanted = torch.stack(env.done), torch.stack(env.scripted)
    theirs = ~kept.acted
    assert (done[theirs] == wanted[theirs]).all()
    assert options(done[kept.acted]) <= {NOTHING, GUARD}
    assert wanted[theirs].unique().numel() > 2


def test_earlier_versions_play_as_they_did(place: Path) -> None:
    env, play_on = collector(place, 6, Opponents(past=2, share=1.0, every=100))
    opposition, policy = play_on.opposition, play_on.policies["fighter"]
    assert opposition is not None
    assert opposition.count == 1  # how it played before learning anything
    always(policy, 1)
    opposition.passed(90, 110)
    assert opposition.count == 2
    always(policy, GUARD)
    opposition.passed(110, 190)
    # Now both that are kept are the one that jabs.
    for name, value in opposition.saved().items():
        opposition._kept["fighter"][name.removeprefix("opponent.")][0] = value[1]  # pyright: ignore[reportPrivateUsage]
    acted = play_on.collect()["fighter"].acted
    done = torch.stack(env.done)
    assert options(done[~acted]) == {NOTHING, 1}
    assert options(done[acted]) == {GUARD}

    # They come back with a Checkpoint.
    saved = opposition.saved()
    _, again = collector(place, 6, Opponents(past=2, share=1.0))
    assert again.opposition is not None
    again.opposition.restore(saved)
    assert again.opposition.count == 2
    assert all((again.opposition.saved()[k] == v).all() for k, v in saved.items())


def test_opponents_have_habits_for_one_episode(place: Path) -> None:
    env, play_on = collector(place, 40, Opponents(past=1, share=1.0, habits=20.0))
    acted = play_on.collect()["fighter"].acted
    done = torch.stack(env.done)
    # Each opponent sticks to its favorite during the first fight, and they are not all the same.
    favorites: set[int] = set()
    for w in range(40):
        chosen = options(done[:30, w][~acted[:30, w]]) - {NOTHING}
        assert len(chosen) <= 2  # the second one where the first one was not possible
        favorites |= chosen
    assert len(favorites) >= 4
    # The learner has none, and still tries everything.
    assert options(done[acted]) == {0, 1, 2, 3, 4, 5}


def test_ratings_follow_from_the_results() -> None:
    won = torch.tensor([[0, 25, 5], [75, 0, 25], [95, 75, 0]], dtype=torch.float64)
    first, second, third = launch.ratings(won)
    assert first == 0
    assert second == pytest.approx(191, abs=25)  # 3 to 1 is 191 points
    assert third - second == pytest.approx(second, abs=40)
    assert max(launch.ratings(torch.tensor([[0.0, 0], [100, 0]]))) < 2000  # and not infinite


@pytest.fixture
def run(place: Path) -> Run:
    settings: dict[str, Any] = presets.config("duel", place)
    settings |= {"steps": 1500, "checkpoint_every": 1000}
    settings["environment"] |= {"worlds": 16, "settings": {"device": "cpu"}}
    settings["ppo"] |= {"ticks": 32, "epochs": 1, "hidden": [8]}
    made = launch.new(place / "runs", "a", settings, 0, within=place)
    assert launch.train(made) == "finished"
    return made


def test_matches_and_ratings_of_a_run(run: Run) -> None:
    names = {name for row in run.metrics() for name in row.values}
    assert {
        f"fighter/score_against_{n}" for n in ("random", "novice", "brawler", "expert")
    } <= names

    first, last = run.checkpoints()[0], run.checkpoints()[-1]
    lost = launch.evaluate(run, first, episodes=12, against="expert")
    assert lost["against"] == "expert"
    assert len(lost["scores"]["fighter"]) == 12  # only the Checkpoint is counted
    assert launch.summary(lost)["fighter"]["score"] < 0.2
    even = launch.evaluate(run, first, episodes=40, against=(run, last))
    assert even["against"] == f"a at {last.step:,}"
    with pytest.raises(LookupError, match="only novice, brawler, expert"):
        launch.evaluate(run, first, episodes=2, against="nobody")

    table = launch.rate(run, games=16, versions=2)
    assert run.ratings() == table
    rating = {player["name"]: player["rating"] for player in table["players"]}
    # They are known to beat each other in this order.
    assert 0 == rating["random"] < rating["brawler"] < rating["expert"]
    assert rating["novice"] < rating["brawler"]
    assert [p["step"] for p in table["players"] if p["run"]] == [first.step, last.step]


def test_both_sides_of_a_match_start_alike(place: Path) -> None:
    env = make("duel", 4, {"device": "cpu"}, place)
    policies = policies_by_group(make_policies(env.spec, PPOConfig(hidden=(8,))))
    always(policies["fighter"], GUARD)
    idle = policies_by_group(make_policies(env.spec, PPOConfig(hidden=(8,))))
    always(idle["fighter"], NOTHING)
    starts = seeds(0, "x", 2).repeat_interleave(2)
    played = play(env, policies, starts, others=learned(env, idle, None))
    assert played.seats["fighter"] == [(0, 0), (1, 1), (2, 0), (3, 1)]
    assert played.scores["fighter"] == [0.5] * 4


def test_rivals_must_say_who_won() -> None:
    with pytest.raises(ValueError, match="rivals must name the reward for winning"):
        GroupSpec(2, {}, {}, ("win",), rivals="won")
