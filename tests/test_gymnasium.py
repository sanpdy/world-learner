from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("gymnasium")

from worldlearner.adapters.gymnasium import gym
from worldlearner.cli import main
from worldlearner.core import Continuous, check_dense, seeds
from worldlearner.learn import ActorCritic, play
from worldlearner.runs import Run, launch
from worldlearner.scene import Replay, scene_of

NAME = "CartPole-v1"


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


def test_the_scene_shows_how_an_episode_ended_and_how_the_next_starts() -> None:
    env = gym(3, "CartPole-v1", max_episode_steps=4)
    source = scene_of(env)
    assert source is not None
    ready = env.reset(torch.tensor([0, 1, 2]))
    assert not source.frames()
    source.watch([1])
    left = {"agent": {"action": torch.zeros(3, 1, dtype=torch.int64)}}
    for tick in range(1, 4):
        ready = env.step(left).ready
        [(world, frame)] = source.frames()
        assert (world, frame.episode, frame.tick, frame.final) == (1, 0, tick, False)
        seen = ready["agent"].observation["observation"][1, 0]
        assert np.isclose(frame.position[1, 0], float(seen[0]))
        assert np.isclose(frame.values[2, 0], float(seen[2]))
    step = env.step(left)
    (_, last), (_, first) = source.frames()
    assert (last.episode, last.tick, last.final) == (0, 4, True)
    assert (first.episode, first.tick, first.final) == (1, 0, False)
    before = step.outcome["agent"].successor["observation"][1, 0, 0]
    after = step.ready["agent"].observation["observation"][1, 0, 0]
    assert np.isclose(last.position[1, 0], float(before))
    assert np.isclose(first.position[1, 0], float(after))
    # The top of a pole that leans right is to the right of its hinge.
    w, _, y, _ = last.rotation[2]
    assert np.sign(2 * w * y) == np.sign(last.values[2, 0])


def test_environments_without_a_drawing_have_no_scene() -> None:
    assert scene_of(gym(1, "Pendulum-v1")) is None


def test_an_evaluation_keeps_replays(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = {
        "environment": {"name": "worldlearner.adapters.gymnasium:gym", "settings": {"id": NAME}},
        "steps": 500,
        "checkpoint_every": 500,
        "ppo": {"epochs": 1, "hidden": [8]},
    }
    run = launch.new(tmp_path, "cartpole", config, seed=0)
    launch.train(run)
    checkpoint = run.checkpoints()[-1]
    plain = launch.evaluate(run, checkpoint, episodes=4)
    result = launch.evaluate(run, checkpoint, episodes=4, record=3)
    assert result["returns"] == plain["returns"]  # being watched changes nothing
    kept = [path for path in run.replays() if path.name in result["replays"]]
    assert len(kept) == 3
    lengths: list[int] = []
    for world, path in enumerate(kept):
        with Replay(path) as replay:
            assert replay.complete
            assert (replay.about["step"], replay.about["world"]) == (checkpoint.step, world)
            lengths.append(replay.last_tick)
    assert set(lengths) <= set(result["lengths"]["agent"])
    assert main(["evaluate", "last", "--root", str(tmp_path), "--record", "1"]) == 0
    assert ".wlreplay" in capsys.readouterr().out
    copied = run.copy(tmp_path / "copy")
    assert len(copied.replays()) == 6


def test_a_sample_is_recorded_with_every_checkpoint_and_changes_nothing(tmp_path: Path) -> None:
    def trained(sample_ticks: int) -> Run:
        config = {
            "environment": {"name": f"{gym.__module__}:gym", "settings": {"id": NAME}},
            "steps": 600,
            "checkpoint_every": 256,
            "sample_ticks": sample_ticks,
            "ppo": {"epochs": 1, "hidden": [8]},
        }
        run = launch.new(tmp_path, "cartpole", config, seed=0)
        launch.train(run)
        return run

    watched, alone = trained(5), trained(0)
    steps = [checkpoint.step for checkpoint in watched.checkpoints()]
    assert [path.name for path in watched.replays()] == [
        f"{step:012d}-{launch.SAMPLE}-0000.wlreplay" for step in steps
    ]
    starts: list[float] = []
    for path in watched.replays():
        with Replay(path) as replay:
            assert (replay.last_tick, replay.complete) == (5, False)
            starts.append(float(replay.at(0).position[1, 0]))
    assert len(set(starts)) == 1
    assert not alone.replays()
    for ours, theirs in zip(watched.checkpoints(), alone.checkpoints(), strict=True):
        one, other = ours.load().policy, theirs.load().policy
        assert all(torch.equal(one[name], other[name]) for name in one)


def test_an_environment_without_a_scene_cannot_be_recorded(tmp_path: Path) -> None:
    place = {"name": "worldlearner.adapters.gymnasium:gym", "settings": {"id": "Pendulum-v1"}}
    config = {"environment": place, "steps": 256, "checkpoint_every": 256, "ppo": {"epochs": 1}}
    run = launch.new(tmp_path, "pendulum", config, seed=0)
    launch.train(run)
    with pytest.raises(LookupError, match="no scene"):
        launch.evaluate(run, run.checkpoints()[-1], episodes=1, record=1)
    assert not run.evaluations()
