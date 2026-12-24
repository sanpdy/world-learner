import json
import math
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from worldlearner import runs
from worldlearner.cli import main
from worldlearner.runs import Run, Status, Writer, files
from worldlearner.runs.provenance import collect

POLICY = {"weight": torch.arange(6.0).reshape(2, 3)}
RESUME = {"moment": torch.ones(4)}


def new(root: Path, name: str = "Cart Pole!") -> Run:
    return runs.create(root, name, {"rate": 0.1}, seed=7, source=root)


def save(writer: Writer, step: int) -> runs.Checkpoint:
    return writer.checkpoint(step, POLICY, RESUME, {"updates": step})


def test_a_run_can_be_created_finished_and_reopened(tmp_path: Path) -> None:
    run = new(tmp_path)
    with run.resume() as writer:
        assert writer.start is None
        assert run.status() is Status.RUNNING
        writer.metrics(10, {"return": 1.5, "loss": math.nan})
        save(writer, 10)
    again = Run(run.folder)
    assert (again.name, again.seed, again.config) == ("Cart Pole!", 7, {"rate": 0.1})
    assert again.status() is Status.FINISHED
    [row] = again.metrics()
    assert row.step == 10
    assert row.values["return"] == 1.5
    assert math.isnan(row.values["loss"])
    latest = again.latest()
    assert latest is not None
    saved = latest.load()
    assert torch.equal(saved.policy["weight"], POLICY["weight"])
    assert torch.equal(saved.resume["moment"], RESUME["moment"])
    assert saved.state == {"updates": 10}


def test_every_ending_is_told_apart(tmp_path: Path) -> None:
    failed, stopped = new(tmp_path), new(tmp_path)
    with pytest.raises(ZeroDivisionError), failed.resume():
        _ = 1 / 0
    with pytest.raises(KeyboardInterrupt), stopped.resume():
        raise KeyboardInterrupt
    assert failed.status() is Status.FAILED
    assert "ZeroDivisionError" in failed.events()[-1]["error"]
    assert stopped.status() is Status.STOPPED
    assert new(tmp_path).status() is Status.INTERRUPTED


def test_only_one_writer_and_none_after_finishing(tmp_path: Path) -> None:
    run = new(tmp_path)
    with run.resume(), pytest.raises(RuntimeError, match="already running"):
        run.resume()
    with pytest.raises(RuntimeError, match="finished"):
        run.resume()


class Crash(BaseException):
    """Stands in for the process dying: nothing in the writer may catch it."""


def test_a_crash_at_any_moment_of_a_checkpoint_keeps_the_previous_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moments = 0
    for moment in range(100):
        run = new(tmp_path / str(moment))
        writer = run.resume()
        first = save(writer, 1)
        remaining = moment

        def dying(real: object) -> object:
            def step(*args: Path) -> None:
                nonlocal remaining
                if remaining == 0:
                    raise Crash
                remaining -= 1
                real(*args)  # type: ignore[operator]

            return step

        with monkeypatch.context() as patch:
            for name in ("sync", "sync_folder", "commit"):
                patch.setattr(files, name, dying(getattr(files, name)))
            try:
                save(writer, 2)
                crashed = False
            except Crash:
                crashed = True
        writer._lock.release()  # pyright: ignore[reportPrivateUsage]

        latest = run.latest()
        assert latest is not None
        latest.load()
        assert run.status() is Status.INTERRUPTED
        if not crashed:
            assert latest.step == 2
            break
        moments += 1
        # The rename is the moment it starts to exist, so a crash just after it keeps the new one.
        assert latest.step == (2 if (first.folder.parent / f"{2:012d}").exists() else 1)
        with run.resume() as writer:
            assert not list(first.folder.parent.glob(files.PARTIAL + "*"))
            save(writer, 3)
    assert moments >= 8


def test_killing_the_process_during_a_checkpoint(tmp_path: Path) -> None:
    run = new(tmp_path)
    script = """
import sys, time
from pathlib import Path
import torch
from worldlearner.runs import Run, files
writer = Run(Path(sys.argv[1])).resume()
big = {"weight": torch.ones(1000)}
writer.metrics(1, {"return": 1.0})
writer.checkpoint(1, big, {}, {})
def hang(*_):
    print("half way", flush=True)
    time.sleep(60)
files.commit = hang
writer.checkpoint(2, big, {}, {})
"""
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(run.folder)], stdout=subprocess.PIPE, text=True
    )
    assert child.stdout is not None
    assert child.stdout.readline().strip() == "half way"
    assert run.status() is Status.RUNNING
    child.kill()
    child.communicate()
    assert run.status() is Status.INTERRUPTED
    assert [c.step for c in run.checkpoints()] == [1]
    with run.resume() as writer:
        assert writer.attempt == 2
        assert writer.start is not None
        assert writer.start.step == 1
    assert [row.step for row in run.metrics()] == [1]


@pytest.mark.parametrize("file", ["policy.safetensors", "state.json", "manifest.json"])
def test_a_damaged_checkpoint_is_skipped_and_replaced(tmp_path: Path, file: str) -> None:
    run = new(tmp_path)
    with pytest.raises(KeyboardInterrupt), run.resume() as writer:
        save(writer, 1)
        path = save(writer, 2).folder / file
        contents = bytearray(path.read_bytes())
        contents[len(contents) // 2] ^= 1
        path.write_bytes(contents)
        raise KeyboardInterrupt
    with pytest.raises(runs.Damaged):
        run.checkpoints()[-1].load()
    with run.resume() as writer:
        assert writer.start is not None
        assert writer.start.step == 1
        save(writer, 2).load()
        with pytest.raises(FileExistsError):
            save(writer, 2)


def test_metrics_after_the_checkpoint_are_undone_by_resuming(tmp_path: Path) -> None:
    run = new(tmp_path)
    with pytest.raises(KeyboardInterrupt), run.resume() as writer:
        writer.metrics(1, {"return": 1})
        save(writer, 1)
        writer.metrics(2, {"return": 2})
        raise KeyboardInterrupt
    # The process also died in the middle of a line.
    with (run.folder / "metrics" / "0001.jsonl").open("ab") as file:
        file.write(b'{"step": 3, "ti')
    with run.resume() as writer:
        writer.metrics(2, {"return": 20})
    assert [(r.step, r.values["return"]) for r in run.metrics()] == [(1, 1), (2, 20)]


def test_a_cut_off_event_is_removed_before_the_next_one(tmp_path: Path) -> None:
    run = new(tmp_path)
    (run.folder / "events.jsonl").write_bytes(b'{"kind": "star')
    assert run.events() == []
    with run.resume():
        pass
    assert [event["kind"] for event in run.events()] == ["started", "finished"]


def test_the_index_can_be_deleted_or_ruined(tmp_path: Path) -> None:
    parent = new(tmp_path, "first")
    with parent.resume() as writer:
        origin = parent.as_parent(save(writer, 5))
    child = runs.create(tmp_path, "second", {}, seed=1, source=tmp_path, parent=origin)
    (tmp_path / "unrelated").mkdir()
    (tmp_path / (files.PARTIAL + "x")).mkdir()
    before = runs.entries(tmp_path)
    assert {(e.id, e.status, e.step, e.parent) for e in before} == {
        (parent.id, "finished", 5, None),
        (child.id, "interrupted", 0, f"{parent.id}@5"),
    }
    index = tmp_path / "index.sqlite"
    index.unlink()
    assert runs.entries(tmp_path) == before
    index.write_bytes(b"not a database" * 1000)
    assert runs.entries(tmp_path) == before


def test_the_index_follows_changes(tmp_path: Path) -> None:
    run, gone = new(tmp_path), new(tmp_path)
    writer = run.resume()
    assert {e.id: e.status for e in runs.entries(tmp_path)}[run.id] == "running"
    save(writer, 9)
    writer.end(Status.STOPPED)
    shutil.rmtree(gone.folder)
    [entry] = runs.entries(tmp_path)
    assert (entry.status, entry.step) == ("stopped", 9)
    (run.folder / "run.json").write_text("{}")
    assert [e.status for e in runs.entries(tmp_path)] == ["damaged"]


def test_a_copy_is_complete_and_independent(tmp_path: Path) -> None:
    run = new(tmp_path / "a")
    with run.resume() as writer:
        save(writer, 1)
    copied = run.copy(tmp_path / "b")
    shutil.rmtree(run.folder)
    latest = copied.latest()
    assert latest is not None
    assert torch.equal(latest.load().policy["weight"], POLICY["weight"])
    assert copied.status() is Status.FINISHED
    with pytest.raises(FileExistsError):
        copied.copy(tmp_path / "b")


class Trap:
    """Writes a file when it is loaded, as a hostile Checkpoint could."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return Path.touch, (self.path,)  # type: ignore[return-value]


@pytest.mark.parametrize("name", ["weights.pt", "weights.safetensors"])
def test_files_that_can_run_code_are_refused(tmp_path: Path, name: str) -> None:
    sprung = tmp_path / "sprung"
    (tmp_path / name).write_bytes(pickle.dumps(Trap(sprung)))
    with pytest.raises(runs.Untrusted):
        runs.load_tensors(tmp_path / name)
    assert not sprung.exists()


def test_a_trusted_file_is_loaded(tmp_path: Path) -> None:
    torch.save(POLICY, tmp_path / "weights.pt")
    loaded = runs.load_tensors(tmp_path / "weights.pt", trusted=True)
    assert torch.equal(loaded["weight"], POLICY["weight"])


def test_tensors_that_share_memory_can_be_saved(tmp_path: Path) -> None:
    shared = torch.arange(4.0)
    with new(tmp_path).resume() as writer:
        saved = writer.checkpoint(1, {"a": shared, "b": shared[1:]}, {}, {}).load()
    assert saved.policy["b"].tolist() == [1, 2, 3]


def git(folder: Path, *args: str, stdin: bytes = b"") -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.autocrlf=false"]
    done = subprocess.run(
        ["git", "-C", str(folder), *who, *args], input=stdin, capture_output=True, check=True
    )
    return done.stdout.decode()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs Git")
def test_uncommitted_source_can_be_restored(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    git(source, "init", "-q")
    git(source, "config", "core.autocrlf", "false")
    (source / "world.py").write_bytes(b"gravity = 1\n")
    (source / ".gitignore").write_bytes(b"secret\n")
    git(source, "add", ".")
    git(source, "commit", "-qm", "x")
    assert collect(source)[0]["source"]["changes"] == "none"

    git(source, "clone", "-q", ".", str(tmp_path / "restored"))
    (source / "world.py").write_bytes(b"gravity = 2\n")
    (source / "new [1].py").write_bytes(b"new = True\n")
    (source / "secret").write_bytes(b"password")
    (source / "big.bin").write_bytes(bytes(3_000_000))
    before = git(source, "status", "--porcelain")
    run = runs.create(tmp_path / "runs", "x", {}, seed=0, source=source)
    assert git(source, "status", "--porcelain") == before

    recorded = run.provenance["source"]
    assert recorded["commit"] == git(source, "rev-parse", "HEAD").strip()
    assert recorded["changes"] == "kept"
    assert recorded["left_out"] == ["big.bin"]
    patch = (run.folder / "changes.patch").read_bytes()
    assert b"password" not in patch
    git(tmp_path / "restored", "apply", stdin=patch)
    assert (tmp_path / "restored" / "world.py").read_bytes() == b"gravity = 2\n"
    assert (tmp_path / "restored" / "new [1].py").read_bytes() == b"new = True\n"


def test_records_hold_no_local_paths(tmp_path: Path) -> None:
    run = new(tmp_path)
    for path in run.folder.glob("*.json"):
        text = json.dumps(json.loads(path.read_text(encoding="utf-8")))
        assert str(Path.home()) not in text
        assert str(tmp_path) not in text


def test_the_commands_list_and_copy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = str(tmp_path / "a")
    assert main(["runs", "--root", root]) == 0
    assert "no Runs" in capsys.readouterr().out
    run = new(tmp_path / "a")
    assert main(["runs", "--root", root]) == 0
    assert run.id in capsys.readouterr().out
    assert main(["copy", run.id[:-2], str(tmp_path / "b"), "--root", root]) == 0
    assert Run(tmp_path / "b" / run.id).name == run.name
    assert main(["copy", "nothing", str(tmp_path / "b"), "--root", root]) == 1
