"""Worlds in another program. A small one stands in for Godot, except in the last tests."""

import os
import shutil
import sys
from functools import partial
from pathlib import Path

import pytest
import torch

from worldlearner.adapters.engine import EngineEnv, EngineError, godot
from worldlearner.core import Continuous, DenseEnv, check_dense
from worldlearner.runs import launch, presets
from worldlearner.scene import scene_of

HERE = Path(__file__).parent
ROVER = HERE.parent / "examples" / "rover" / "game"


def small(worlds: int, programs: int = 1) -> EngineEnv:
    def command(port: int, share: int) -> list[str]:
        return [sys.executable, str(HERE / "small_engine.py"), str(port), str(share)]

    return EngineEnv(worlds, command, programs, wait=20)


def adding(worlds: int, two: bool = False) -> dict[str, dict[str, torch.Tensor]]:
    lean = torch.arange(worlds * 2 * 3).view(worlds, 2, 3).float() / 100
    return {"pair": {"add": torch.full((worlds, 2), int(two)), "lean": lean}}


@pytest.mark.parametrize("programs", [1, 3])
def test_worlds_in_another_program_keep_the_contract(programs: int) -> None:
    report = check_dense(partial(small, programs=programs), ticks=100)
    assert not report.problems, report.problems
    assert report.seen["agent endings"]


def test_every_number_and_picture_arrives_in_its_place() -> None:
    env = small(7, programs=3)
    group = env.spec.groups["pair"]
    assert group.action["lean"] == Continuous(3)
    assert env.spec.max_ticks == 8
    seeds = torch.tensor([3, 5, 0, 9, 1, 8, 2])
    seen = env.reset(seeds)["pair"].observation
    for picture_of in (seeds, seeds + 2):
        assert torch.equal(seen["count"][..., 0], picture_of[:, None].expand(7, 2).float())
        red = seen["eye"][:, :, 0] * 255
        assert torch.allclose(red, picture_of[:, None, None, None].expand(7, 2, 2, 3).float())
        blue = seen["eye"][:, :, 2] * 255
        assert torch.allclose(blue[:, :, 1, 2], torch.tensor([100.0, 101.0]).expand(7, 2))
        assert blue.sum() == blue[:, :, 1, 2].sum()
        step = env.step(adding(7, two=True))
        seen = step.ready["pair"].observation
    out = step.outcome["pair"]
    assert torch.allclose(out.reward_terms[..., 1], adding(7)["pair"]["lean"].sum(-1))
    env.close()


def test_the_picture_before_the_end_is_not_the_one_after_it() -> None:
    env = small(2)
    env.reset(torch.tensor([5, 9]))
    step = env.step(adding(2, two=True))
    while not step.world_ended[1]:
        step = env.step(adding(2, two=True))
    out, now = step.outcome["pair"], step.ready["pair"]
    assert out.terminated[1].all()
    assert not out.terminated[0].any()
    assert (out.successor["eye"][1, 0, 0] * 255).round().unique().tolist() == [21]
    assert (now.observation["eye"][1, 0, 0] * 255).round().unique().tolist() == [0]  # seed 9 + 1
    assert torch.equal(out.successor["eye"][0], now.observation["eye"][0])
    env.close()


def test_the_scene_of_any_program_can_be_watched() -> None:
    env = small(5, programs=2)
    source = scene_of(env)
    assert source is not None
    source.watch([4, 1])
    env.reset(torch.tensor([0, 1, 2, 3, 14]))
    shown = {world: frame.numbers.tolist() for world, frame in source.frames()}
    assert shown == {1: [1.0], 4: [4.0]}
    for _ in range(8):
        env.step(adding(5))
    ends = [(world, frame.final, frame.tick) for world, frame in source.frames()]
    assert ends == [(1, True, 8), (1, False, 0), (4, True, 8), (4, False, 0)]
    for _, frame in source.frames():
        frame.check(source.description)
    env.close()


@pytest.mark.parametrize(
    ("way", "message"),
    [
        ("start", "ended before it connected\nIt said:\n  the engine has no wheels"),
        ("protocol", "speaks protocol 2, not 1"),
        ("token", "another program answered"),
        ("slow", "Cameras need a graphics card"),
        ("crash", "went away\nIt said:\n  out of fuel"),
        ("fail", "the road ends here"),
        ("nan", r"see\(\): count of pair has a number that is not finite"),
        ("long", "too long by 1 bytes"),
    ],
)
def test_it_says_what_went_wrong(way: str, message: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SMALL_ENGINE_BREAK", way)
    with pytest.raises(EngineError, match=message):
        env: DenseEnv = small(2, programs=2)
        env.reset(torch.tensor([0, 0]))
        for _ in range(5):
            env.step(adding(2))


def test_no_program_is_left_behind() -> None:
    env = small(4, programs=2)
    running = [program._process for program in env._programs]  # pyright: ignore[reportPrivateUsage]
    env.close()
    assert all(process.poll() is not None for process in running)
    with pytest.raises(EngineError, match="closed"):
        env.reset(torch.zeros(4, dtype=torch.int64))


def test_the_example_is_a_complete_world() -> None:
    place = ROVER.parents[1]
    assert presets.worlds(place) == ["rover"]
    settings = launch.complete_settings(presets.config("rover", place), place)
    assert settings["ppo"]["channels"]  # it has to understand pictures


def test_without_godot_it_says_how_to_find_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GODOT", raising=False)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(EngineError, match="environment variable GODOT"):
        godot(1, ROVER)


# --- With Godot itself ---------------------------------------------------------------------------

needs_godot = pytest.mark.skipif(
    not (os.environ.get("GODOT") or shutil.which("godot")), reason="Godot is not here"
)


@needs_godot
def test_a_godot_game_keeps_the_contract() -> None:
    report = check_dense(partial(godot, game=ROVER), worlds=4, ticks=250)
    assert not report.problems, report.problems
    assert report.seen["agent endings"]


@needs_godot
def test_the_rover_sees_where_it_is_from_the_first_picture_on() -> None:
    """The second picture of an episode shows nearly the same as the first one."""
    env = godot(6, ROVER)
    first = env.reset(torch.arange(6))["rover"].observation["eye"]
    still = {"rover": {"drive": torch.full((6, 1), 3)}}  # turning is slow at first
    step = env.step(still)
    eye = step.ready["rover"].observation["eye"]
    for _ in range(200):
        step = env.step(still)
        eye = step.ready["rover"].observation["eye"]
        if step.world_ended.any():
            first = eye
    assert step.elapsed_ticks.tolist() == [1] * 6  # so `first` is from after a new start
    assert first.std() > 0.05
    assert ((eye - first).abs().mean((1, 2, 3, 4)) < 0.12).all()
    env.close()
