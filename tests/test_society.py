"""A society of agents that think slowly, make mistakes, are born and die."""

from collections import Counter
from pathlib import Path

import pytest
import torch

from worldlearner.core import DenseAsEvents, Events, Reply, check_events, make
from worldlearner.kit import templates
from worldlearner.learn import Pace, PPOConfig, converse, make_policies, policies_by_group, thinks
from worldlearner.scene import Recording, Replay, scene_of


def village(patience: int | None, worlds: int = 1) -> DenseAsEvents:
    env = make("village", worlds, {"places": 10, "device": "cpu"}, Path(templates.__file__).parent)
    return DenseAsEvents(env, patience)


@pytest.mark.parametrize("patience", [0, 1, 5])
def test_the_village_does_not_wait(patience: int) -> None:
    report = check_events(lambda: village(patience, 2), seeds=(3, 4), rounds=400)
    assert report.ok, "\n".join(map(str, report.problems))
    for name in ("births", "exits", "applied", "rejected", "cancelled", "late replies"):
        assert report.seen[name] > 0, name


def test_a_slow_society_lives_and_can_be_seen_again(tmp_path: Path) -> None:
    env = village(patience=4)
    policies = policies_by_group(make_policies(env.spec, PPOConfig(hidden=(16,))))
    scene = scene_of(env.env)
    assert scene
    scene.watch([0])
    path, drawn = tmp_path / "society.wlreplay", list[bytes]()
    pace = Pace((0, 7), silent=0.05, mistaken=0.05)
    seen: list[Events] = []
    with Recording(path, scene.description) as recording:
        thinker = thinks(policies, torch.Generator().manual_seed(0))
        for events in converse(env, thinker, [1], until=599, pace=pace):
            seen.append(events)
            frame = scene.frames()[0][1]
            recording.add(frame)
            drawn.append(frame.position.tobytes())
            if frame.final:
                break

    asked = {d.request: d for e in seen for d in e.decisions}
    ended = Counter(r.request for e in seen for r in e.resolutions)
    left_open = {r for r, d in asked.items() if d.time >= seen[-1].time - 5}
    assert max(ended.values()) == 1
    assert set(asked) - left_open <= set(ended) <= set(asked)
    status = Counter((r.status, r.reason) for e in seen for r in e.resolutions)
    assert status["applied", ""] > 0
    assert status["cancelled", "no answer in time"] > 0
    assert status["cancelled", "the agent left"] > 0
    assert sum(len(e.refusals) for e in seen) > 0

    # Whoever left got a last reward in the same moment, and nothing afterwards.
    gone: set[tuple[str, int]] = set()
    for events in seen:
        paid = {(r.group, r.occupant): r.ending for r in events.results}
        assert not gone & set(paid)
        for life in events.exited:
            assert paid[life.group, life.occupant]
            gone.add((life.group, life.occupant))
    assert len(gone) >= 10

    with Replay(path) as replay:  # it needs nothing but the file
        assert [frame.position.tobytes() for frame in replay] == drawn


def test_an_answer_for_the_dead_is_not_used_by_whoever_comes_next() -> None:
    env = village(patience=10_000)  # nobody runs out of time
    events = env.reset([0])
    old = [d.request for d in events.decisions]
    dead = 0
    while dead < len(old):  # nobody does anything, so all of them die and a new village begins
        events = env.advance([], events.time + 1)
        dead += len(events.exited)
    new = events.decisions
    assert len(new) == len(old)

    late = [Reply(request, {"move": torch.tensor(1), "do": torch.tensor(0)}) for request in old]
    events = env.advance(late, events.time)
    assert [(r.request, r.reason) for r in events.refusals] == [(r, "already ended") for r in old]
    assert not events.resolutions
    # The newcomers can still answer for themselves.
    events = env.advance([Reply(d.request, late[0].action) for d in new], events.time)
    assert [r.status for r in events.resolutions] == ["applied"] * len(new)


def test_a_world_that_goes_on_needs_a_way_to_do_nothing() -> None:
    chess = make("minichess", 1, {"device": "cpu"}, Path(templates.__file__).parent)
    env = DenseAsEvents(chess, patience=0)
    env.reset([0])
    with pytest.raises(ValueError, match="must always be allowed"):
        env.advance([], 1)
