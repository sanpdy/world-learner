from functools import partial

import pytest
import torch

pytest.importorskip("gymnasium")

from worldlearner.adapters.gymnasium import gym
from worldlearner.core import Continuous, check_dense, seeds
from worldlearner.learn import ActorCritic, play


@pytest.mark.parametrize("name", ["CartPole-v1", "Pendulum-v1", "Taxi-v4"])
def test_imported_environments_keep_the_contract(name: str) -> None:
    report = check_dense(partial(gym, id=name))
    assert not report.problems, report.problems
    assert report.seen["agent endings"]


def test_continuous_actions_keep_their_units() -> None:
    env = gym(1, "Pendulum-v1")
    assert env.spec.groups["agent"].action["action"] == Continuous(1, -2.0, 2.0)
    env.reset(torch.tensor([0]))
    still = env.step({"agent": {"action": torch.zeros(1, 1, 1)}})
    assert still.outcome["agent"].reward.item() < 0


def test_an_evaluation_counts_one_episode_per_world() -> None:
    env = gym(30, "CartPole-v1")
    policy = ActorCritic(env.spec.groups["agent"], (8,))
    random = torch.Generator().manual_seed(0)
    played = play(env, {"agent": policy}, seeds(0, "x", 30), random=random)
    assert len(played.returns["agent"]) == 30
    assert played.returns["agent"] == played.lengths["agent"]


def test_a_cut_off_episode_is_not_a_final_one() -> None:
    env = gym(2, "CartPole-v1", max_episode_steps=3)
    env.reset(torch.tensor([0, 1]))
    left = {"agent": {"action": torch.zeros(2, 1, dtype=torch.int64)}}
    env.step(left)
    env.step(left)
    step = env.step(left)
    out = step.outcome["agent"]
    assert out.truncated.all()
    assert not out.terminated.any()
    assert step.ready["agent"].is_first.all()
    assert not torch.equal(
        out.successor["observation"], step.ready["agent"].observation["observation"]
    )
