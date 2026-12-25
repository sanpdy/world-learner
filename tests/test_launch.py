import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from worldlearner.cli import main
from worldlearner.runs import Damaged, Run, Status, Unavailable, launch

CONFIG: dict[str, Any] = {
    "environment": {"name": "small_worlds:ledge", "worlds": 8},
    "steps": 2000,
    "checkpoint_every": 500,
    "ppo": {"ticks": 16, "epochs": 2, "batches": 1, "hidden": [16]},
}


def test_a_run_trains_and_is_evaluated_apart_from_training(tmp_path: Path) -> None:
    run = launch.new(tmp_path, "ledge", CONFIG, seed=1)
    assert launch.train(run) is Status.FINISHED
    assert [c.step for c in run.checkpoints()] == [0, 512, 1024, 1536, 2048]
    assert [m.step for m in run.metrics()] == list(range(256, 2049, 256))
    assert run.config["ppo"]["discount"] == 0.99  # the settings that were not given are recorded
    metrics = run.metrics()

    first, last = run.checkpoints()[0], run.checkpoints()[-1]
    result = launch.evaluate(run, last, episodes=20)
    launch.evaluate(run, first, episodes=5, sample=True)
    assert [e["step"] for e in run.evaluations()] == [2048, 0]
    assert run.evaluations()[0]["returns"] == result["returns"]
    assert launch.evaluate(run, last, episodes=20)["returns"] == result["returns"]
    assert run.metrics() == metrics


def test_bad_settings_leave_no_run_behind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no setting stps"):
        launch.new(tmp_path, "x", CONFIG | {"stps": 1}, seed=0)
    assert not list(tmp_path.iterdir())


def test_a_stopped_run_continues_where_it_was(tmp_path: Path) -> None:
    run = launch.new(tmp_path, "ledge", CONFIG, seed=1)
    calls = iter([False, False, False, True])
    assert launch.train(run, stop=lambda: next(calls)) is Status.STOPPED
    assert run.status() is Status.STOPPED
    assert run.checkpoints()[-1].step == 768
    assert launch.train(run) is Status.FINISHED
    assert [m.step for m in run.metrics()] == list(range(256, 2049, 256))
    assert [e["step"] for e in run.events() if e["kind"] == "started"] == [0, 768]


def test_another_process_can_ask_a_run_to_stop(tmp_path: Path) -> None:
    run = launch.new(tmp_path, "ledge", CONFIG, seed=1)
    with pytest.raises(Unavailable, match="not running"):
        run.ask_to_stop()

    def ask(step: int, _: object) -> None:
        if step == 512:
            Run(run.folder).ask_to_stop()

    assert launch.train(run, report=ask) is Status.STOPPED
    assert run.checkpoints()[-1].step == 512
    assert launch.train(run) is Status.FINISHED


def test_a_fork_starts_from_the_policy_and_needs_no_parent(tmp_path: Path) -> None:
    parent = launch.new(tmp_path, "ledge", CONFIG, seed=1)
    launch.train(parent)
    origin = parent.checkpoints()[2]
    changed = parent.config | {"reward_weights": {"fell": 5.0}, "steps": 500}
    child = launch.fork(parent, origin, "careful", changed, seed=2)
    assert child.parent == (parent.id, 1024, origin.digest)
    start, source = child.checkpoints()[0].load(), origin.load()
    assert all(torch.equal(start.policy[k], source.policy[k]) for k in source.policy)
    (parent.folder / "run.json").unlink()
    assert launch.train(child) is Status.FINISHED
    assert child.metrics()[0].step == 256
    assert parent.config["reward_weights"] == {}


def test_a_fork_without_its_first_checkpoint_does_not_start_from_nothing(tmp_path: Path) -> None:
    parent = launch.new(tmp_path, "ledge", CONFIG, seed=1)
    launch.train(parent)
    child = launch.fork(parent, parent.checkpoints()[-1], "child", CONFIG, seed=2)
    (child.checkpoints()[0].folder / "state.json").unlink()
    with pytest.raises(Damaged):
        launch.train(child)


def test_a_killed_training_process_can_be_resumed(tmp_path: Path) -> None:
    long = CONFIG | {"steps": 10_000_000, "checkpoint_every": 1000}
    path = tmp_path / "long.json"
    path.write_text(json.dumps(long), encoding="utf-8")
    root = tmp_path / "runs"
    command = [sys.executable, "-c", "import sys; from worldlearner.cli import main; main()"]
    child = subprocess.Popen(
        [*command, "train", str(path), "--root", str(root)],
        env=os.environ | {"PYTHONPATH": str(Path(__file__).parent)},
        stdout=subprocess.PIPE,
        text=True,
    )
    assert child.stdout is not None
    run = Run(root / child.stdout.readline().strip())
    deadline = time.monotonic() + 60
    while len(run.checkpoints()) < 4 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert run.status() is Status.RUNNING
    child.kill()
    child.communicate()
    assert run.status() is Status.INTERRUPTED
    latest = run.latest()
    assert latest is not None
    assert latest.step >= 3000

    calls = iter([False, True])
    launch.train(run, stop=lambda: next(calls))
    steps = [m.step for m in run.metrics()]
    assert steps == list(range(256, latest.step + 257, 256))  # no gap and nothing twice


def test_training_warns_about_simulations_that_break_down(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def train(run: Run, *, stop: object, report: Callable[..., None]) -> Status:
        del run, stop
        for step, broken in enumerate((0.0, 2.0, 3.0)):
            clock.append(clock[-1] + 2)
            report(step, {"failed_worlds": broken, "steps_per_second": 10.0})
        return Status.FINISHED

    clock = [0.0]
    path = tmp_path / "small.json"
    path.write_text(json.dumps(CONFIG), encoding="utf-8")
    monkeypatch.setattr(launch, "train", train)
    monkeypatch.setattr("worldlearner.cli.time.monotonic", lambda: clock[-1])
    assert main(["train", str(path), "--root", str(tmp_path / "runs")]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("step")]
    assert "WARNING" not in lines[0]
    assert "WARNING: simulations broke down 2 times" in lines[1]
    assert "WARNING: simulations broke down 5 times" in lines[2]


def test_the_commands_go_from_training_to_a_fork(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, root = tmp_path / "small.json", str(tmp_path / "runs")
    path.write_text(json.dumps(CONFIG), encoding="utf-8")
    assert main(["train", str(path), "--root", root, "--set", "steps=600"]) == 0
    assert main(["evaluate", "last", "--root", root, "--episodes", "5"]) == 0
    out = capsys.readouterr().out
    assert "next to acting at random" in out
    table = out[out.index("walker: ") :].splitlines()
    assert table[1].split()[:5] == ["actions", "return", "spread", "lowest", "ticks"]
    assert [row[:14].strip() for row in table[2:5]] == ["most likely", "sampled", "random"]
    assert main(["train", str(path), "--root", root, "--show"]) == 0
    assert json.loads(capsys.readouterr().out)["ppo"]["clip"] == 0.2
    weight = "reward_weights.fell=3"
    command = ["fork", "last", "--root", root, "--checkpoint", "512", "--set", weight]
    assert main(command) == 0
    assert main(["runs", "--root", root]) == 0
    assert "@512" in capsys.readouterr().out
    assert main(["evaluate", "small", "--root", root]) == 1
    assert "could be any of" in capsys.readouterr().err
    assert main(["resume", "last", "--root", root]) == 1
    assert "is finished" in capsys.readouterr().err
    assert main(["train", str(path), "--root", root, "--set", "steps.x=1"]) == 1
    assert main(["train", "nothing", "--root", root]) == 1
