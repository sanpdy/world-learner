from pathlib import Path
from typing import Any

import pytest
import torch

from worldlearner.runs import Run, launch, live
from worldlearner.scene import Replay

CONFIG: dict[str, Any] = {
    "environment": {
        "name": "worldlearner.adapters.gymnasium:gym",
        "worlds": 16,
        "settings": {"id": "CartPole-v1"},
    },
    "steps": 24_000,
    "checkpoint_every": 24_000,
    "sample_ticks": 0,
    "ppo": {"ticks": 50, "epochs": 1, "batches": 1, "hidden": [8]},
}


def weights(run: Run) -> dict[str, torch.Tensor]:
    saved = run.checkpoints()[-1].load()
    found: dict[str, torch.Tensor] = {}

    def look(name: str, value: Any) -> None:
        if isinstance(value, torch.Tensor):
            found[name] = value
        elif isinstance(value, dict):
            for key, inner in value.items():  # pyright: ignore[reportUnknownVariableType]
                look(f"{name}/{key}", inner)

    for index, part in enumerate(saved):
        look(str(index), part)
    assert found
    return found


def test_a_world_is_watched_while_it_is_learned_and_learning_stays_the_same(
    tmp_path: Path,
) -> None:
    pieces: dict[int, tuple[dict[str, Any], list[int], bool]] = {}

    def watch(step: int, _: object) -> None:
        after = max(pieces, default=-1)
        for about in live.ask(run.folder, after):
            with Replay(live.piece(run.folder, about["name"])) as replay:
                frames = list(replay)
            pieces[about["number"]] = (about, [f.tick for f in frames], frames[-1].final)

    alone = launch.new(tmp_path, "alone", CONFIG, seed=1)
    launch.train(alone)
    run = launch.new(tmp_path, "watched", CONFIG, seed=1)
    launch.train(run, report=watch)

    assert len(pieces) > 3
    assert list(pieces) == list(range(len(pieces)))
    for (_, ticks, _), (_, later, _) in zip(
        pieces.values(), list(pieces.values())[1:], strict=False
    ):
        # The same episode goes on where the last piece ended, or another one is shown.
        assert later[0] in (ticks[-1], 0, 1) or later[0] < ticks[-1]
    for _, ticks, _ in pieces.values():
        assert ticks == list(range(ticks[0], ticks[-1] + 1))
    steps = [about["step"] for about, _, _ in pieces.values()]
    assert steps == sorted(steps)
    assert steps[-1] > steps[0]

    for name, value in weights(alone).items():
        assert torch.equal(value, weights(run)[name]), name
    assert not list(run.folder.glob(".partial-*"))


def test_nothing_is_drawn_without_a_viewer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object) -> None:
        raise AssertionError("a world was drawn")

    monkeypatch.setattr(live.Live, "_watch", refuse)
    run = launch.new(tmp_path, "alone", CONFIG, seed=1)
    launch.train(run)
    assert not list(run.folder.glob(".partial-*"))


def test_a_viewer_who_left_is_noticed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live, "PATIENCE", -60.0)  # whoever asks has left long ago
    drawn: list[int] = []
    monkeypatch.setattr(live.Live, "_watch", lambda _, world: drawn.append(world))  # pyright: ignore

    def once(step: int, _: object) -> None:
        if not (run.folder / live.ASKED).exists():
            live.ask(run.folder, -1)

    run = launch.new(tmp_path, "left", CONFIG, seed=1)
    launch.train(run, report=once)
    assert not drawn


def test_only_pieces_are_handed_out(tmp_path: Path) -> None:
    run = launch.new(tmp_path, "x", CONFIG, seed=1)
    with pytest.raises(LookupError):
        live.piece(run.folder, "../config.json")
