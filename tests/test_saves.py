import json
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import torch

from worldlearner.core import DenseEnv, Lasting, Ready, Step, check_dense, make, seeds
from worldlearner.kit import templates
from worldlearner.runs import Damaged, saves
from worldlearner.scene import Replay

SMALL = {"people": 60, "device": "cpu"}
LONG = 45
"""Ticks after which a realm is worth keeping when somebody leaves it: more than 10 seconds."""
WORLD = {"world": "town", "life": "a", "left": True}


class Live:
    """A world that goes on in a process of its own, as the Studio starts it."""

    def __init__(self, folder: Path, *more: str) -> None:
        self.folder, self.written = folder, bytearray()
        self.process = subprocess.Popen(
            [sys.executable, "-m", "worldlearner", "host", "town", *more],
            cwd=folder,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )

    def tell(self, **command: Any) -> None:
        assert self.process.stdin
        self.process.stdin.write(json.dumps(command).encode() + b"\n")

    def until(self, frames: int) -> None:
        assert self.process.stdout
        while self.written.count(b"TICK") < frames:
            part = self.process.stdout.read(1 << 16)
            assert part, "it ended"
            self.written.extend(part)

    def reach(self, tick: int) -> None:
        """Read until there is a frame of this tick, or a later one."""
        while True:
            at = self.written.rfind(b"TICK")
            whole = at >= 0 and len(self.written) >= at + 20
            if whole and struct.unpack_from("<q", self.written, at + 12)[0] >= tick:
                return
            self.until(self.written.count(b"TICK") + 1)

    def end(self) -> Replay:
        assert self.process.stdin and self.process.stdout
        self.process.stdin.close()
        self.written.extend(self.process.stdout.read())
        self.process.stdout.close()
        assert self.process.wait(30) == 0
        file = self.folder / "live.wlreplay"
        file.write_bytes(bytes(self.written))
        return Replay(file)


def test_a_live_world_is_saved_and_goes_on_later(tmp_path: Path) -> None:
    templates.copy("realm", tmp_path / "town")
    runs, picture = tmp_path / "runs", saves.PICTURE + "AAAA"
    live = Live(tmp_path, f"--settings={json.dumps(SMALL)}")
    live.until(1)
    live.tell(do="speed", times=1000)
    live.reach(LONG)
    live.tell(do="pause")
    live.tell(do="picture", data=picture)
    name = saves.new_id("town")
    live.tell(do="save", id=name)
    until = time.monotonic() + 30
    while not (found := [one for one in saves.entries(runs) if one["id"] == name]):
        assert time.monotonic() < until, "it was not saved"
        time.sleep(0.02)
    (mine,) = found
    live.tell(do="tick")
    live.reach(mine["tick"] + 1)
    with live.end() as replay:
        last = replay.at(replay.last_tick)
    assert (mine["left"], mine["picture"], mine["settings"]["people"]) == (False, picture, 60)
    assert mine["there"]["person"] > 0 and mine["seconds"] > 10

    # The rules may change or go, but this world keeps those that it had.
    (tmp_path / "town" / "world.py").write_text("nothing is left", encoding="utf-8")
    kept = saves.load(runs, name)
    again = Live(tmp_path, f"--saved={name}")
    # Frames that follow each other too quickly are left out, but not while it stands still.
    again.tell(do="pause")
    again.tell(do="tick")
    again.reach(last.tick)
    with again.end() as replay:
        assert replay.first_tick == mine["tick"] < replay.last_tick
        assert replay.about["history"] == kept.history != []
        assert replay.about["lasting"]
        assert replay.about["past"] == kept.past
        people = [body for body in kept.past["bodies"] if body[1] == 0]
        assert len(people) >= mine["there"]["person"] and kept.past["sizes"]
        # It does what the first one did when it went on.
        assert last.tick == mine["tick"] + 1
        assert replay.at(last.tick).tick == last.tick
        assert replay.at(last.tick).entity.tolist() == last.entity.tolist()
        assert replay.at(last.tick).values.tolist() == last.values.tolist()


def test_a_world_that_was_left_is_there_later(tmp_path: Path) -> None:
    templates.copy("realm", tmp_path / "town")
    runs = tmp_path / "runs"
    # Whoever only had a look leaves nothing behind.
    glance = Live(tmp_path, f"--settings={json.dumps(SMALL)}")
    glance.until(2)
    glance.end().close()
    assert saves.entries(runs) == []
    live = Live(tmp_path, f"--settings={json.dumps(SMALL)}")
    live.tell(do="speed", times=1000)
    live.reach(LONG)
    live.end().close()
    (first,) = saves.entries(runs)
    assert first["left"]
    # The same world left once more takes the place of the first.
    live = Live(tmp_path, f"--saved={first['id']}")
    live.tell(do="speed", times=1000)
    live.reach(first["tick"] + LONG)
    live.end().close()
    (second,) = saves.entries(runs)
    assert second["life"] == first["life"] and second["tick"] > first["tick"]


def test_a_world_is_saved_even_if_nobody_reads_its_frames_any_more(tmp_path: Path) -> None:
    templates.copy("realm", tmp_path / "town")
    live = Live(tmp_path, f"--settings={json.dumps(SMALL)}")
    live.tell(do="speed", times=1000)
    live.reach(LONG)
    time.sleep(2)  # by now it waits for room to write the next frame
    assert live.process.stdin and live.process.stdout
    live.process.stdin.close()
    assert live.process.wait(30) == 0
    live.process.stdout.close()
    assert [one["left"] for one in saves.entries(tmp_path / "runs")] == [True]


def _save(root: Path, **more: Any) -> str:
    name = saves.new_id("town")
    saves.write(root, name, {**WORLD, **more}, [], {"x": torch.ones(2)}, {"town/world.py": b"1"})
    return name


def test_only_the_newest_worlds_that_were_left_are_kept(tmp_path: Path) -> None:
    mine = _save(tmp_path, left=False)
    elsewhere = _save(tmp_path, world="other")
    left: list[str] = []
    for life in range(saves.LEFT + 3):
        left.append(_save(tmp_path, life=str(life)))
        saves.tidy(tmp_path, left[-1])
    names = {one["id"] for one in saves.entries(tmp_path)}
    assert {mine, elsewhere, left[-1]} <= names and len(names) == saves.LEFT + 2


def test_what_is_not_a_saved_world_is_refused(tmp_path: Path) -> None:
    name = _save(tmp_path, picture="https://example.org/x.jpg")
    assert saves.entries(tmp_path)[0]["picture"] == ""
    for wrong in ("../runs", "", saves.new_id("town")):
        with pytest.raises(LookupError, match="no saved world"):
            saves.load(tmp_path, wrong)
        with pytest.raises(LookupError, match="no saved world"):
            saves.remove(tmp_path, wrong)
    (tmp_path / saves.FOLDER / name / saves.HISTORY).write_text("[", encoding="utf-8")
    with pytest.raises(Damaged, match="cannot be read"):
        saves.load(tmp_path, name)
    saves.remove(tmp_path, name)
    assert saves.entries(tmp_path) == []


def test_the_code_of_a_world_is_kept_without_what_is_not_code(tmp_path: Path) -> None:
    for path in ("town/world.py", "town/art/tree.glb", "town/.git/x", "town/__pycache__/y"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("1", encoding="utf-8")
    assert saves.read_code(tmp_path / "town") == {"town/world.py": b"1"}


def test_a_world_with_a_secret_memory_is_found_out(tmp_path: Path) -> None:
    templates.copy("runner", tmp_path / "town")

    class Forgetful:
        """Counts its ticks beside its state."""

        def __init__(self, env: DenseEnv) -> None:
            assert isinstance(env, Lasting)
            self.env, self.lasting, self.count = env, env, 0
            self.spec, self.num_worlds, self.device = env.spec, env.num_worlds, env.device

        def reset(self, seeds: torch.Tensor) -> Any:
            return self.env.reset(seeds)

        def keep(self) -> Any:
            return self.lasting.keep()

        def go_on(self, kept: Any) -> Any:
            return self.lasting.go_on(kept)

        def step(self, actions: Any) -> Step:
            step, self.count = self.env.step(actions), self.count + 1
            ready: dict[str, Ready] = {}
            for name, now in step.ready.items():
                late = self.count > 100
                seen = {k: v * 0 if late else v for k, v in now.observation.items()}
                ready[name] = now._replace(observation=seen)
            return step._replace(ready=ready)

        def close(self) -> None:
            self.env.close()

    def build(worlds: int) -> DenseEnv:
        return Forgetful(make("town", worlds, {}, tmp_path))

    report = check_dense(build, worlds=2, ticks=240)
    said = [problem for problem in report.problems if "a saved world" in problem.message]
    assert said and "in its state" in said[0].fix


def test_a_world_does_not_go_on_under_other_rules(tmp_path: Path) -> None:
    templates.copy("runner", tmp_path / "town")
    env = make("town", 1, {}, tmp_path)
    assert isinstance(env, Lasting)
    env.reset(seeds(0, "x", 1))
    kept = dict(env.keep())
    part = next(name for name in kept if name.startswith("state."))
    with pytest.raises(ValueError, match="under other rules"):
        env.go_on({**kept, part: torch.zeros(1, 99)})
    del kept[part]
    with pytest.raises(ValueError, match="under other rules"):
        env.go_on(kept)
