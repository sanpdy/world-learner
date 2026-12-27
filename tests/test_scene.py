import dataclasses
import json
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from worldlearner.scene import (
    BadReplay,
    Kind,
    Layer,
    Recording,
    Replay,
    SceneDescription,
    SceneEvent,
    SceneFrame,
    Shape,
    Stream,
    Tile,
    Value,
)
from worldlearner.scene import replay as replay_module

TOWN = SceneDescription(
    dimensions=3,
    seconds_per_tick=0.1,
    low=(-5, -5, 0),
    high=(5, 5, 2),
    kinds=(
        Kind("house", (Shape("box", (2, 2, 2), (0, 0, 1)),)),
        Kind(
            "person", (Shape("sphere", (0.5,)),), (Value("health"), Value("coins", 0, 99)), "blue"
        ),
    ),
    numbers=(Value("day", 0, 365),),
)


def town(tick: int, *, final: bool = False) -> SceneFrame:
    """People come and go: one more arrives at each tick, and one leaves at every third."""
    people = np.arange(tick // 3, tick + 1)
    count = len(people)
    turn = np.zeros((count, 4))
    turn[:, 0] = 1
    return SceneFrame(
        episode=0,
        tick=tick,
        entity=people.astype(np.int32),
        kind=(people % 2).astype(np.int32),
        position=np.stack([people, people * tick, people * 0], 1).astype(np.float32),
        rotation=turn.astype(np.float32),
        values=np.stack([people / 1000, people % 99], 1).astype(np.float32),
        numbers=np.array([tick / 10], np.float32),
        events=(SceneEvent(tick, "born", tick, text="héllo", small=tick % 2 == 0),)
        if tick % 5 == 0
        else (),
        final=final,
    )


def same(a: SceneFrame, b: SceneFrame) -> bool:
    left, right = vars(a), vars(b)
    return all(np.array_equal(left[name], right[name]) for name in left)


def record(path: Path, frames: list[SceneFrame]) -> Path:
    with Recording(path, TOWN, {"seed": 3}) as recording:
        for frame in frames:
            recording.add(frame)
    return path


@pytest.fixture
def full(tmp_path: Path) -> Path:
    return record(tmp_path / "town.wlreplay", [town(t, final=t == 299) for t in range(300)])


def test_any_tick_can_be_looked_up_in_any_order(full: Path) -> None:
    with Replay(full) as replay:
        assert replay.description == TOWN
        assert replay.about == {"seed": 3}
        assert (replay.first_tick, replay.last_tick, replay.complete) == (0, 299, True)
        for tick in np.random.default_rng(0).permutation(300):
            assert same(replay.at(int(tick)), town(int(tick), final=tick == 299))
        assert replay.at(10_000).tick == 299
        assert [frame.tick for frame in replay] == list(range(300))
        with pytest.raises(IndexError):
            replay.at(-1)


def test_ticks_that_were_left_out_show_the_one_before(tmp_path: Path) -> None:
    path = record(tmp_path / "x", [town(t) for t in range(4, 1000, 4)])
    with Replay(path) as replay:
        assert [replay.at(t).tick for t in (4, 7, 8, 259, 260, 261)] == [4, 4, 8, 256, 260, 260]
        assert not replay.complete
        assert replay.last_tick == 996
        with pytest.raises(IndexError):
            replay.at(3)


def test_a_recording_that_was_cut_short_is_readable(full: Path) -> None:
    contents = full.read_bytes()
    full.write_bytes(contents[: len(contents) * 2 // 3])
    with Replay(full) as replay:
        assert not replay.complete
        assert replay.last_tick % 64 == 63
        for tick in range(replay.last_tick + 1):
            assert same(replay.at(tick), town(tick))


def test_damage_is_noticed(full: Path) -> None:
    contents = bytearray(full.read_bytes())
    contents[len(contents) // 2] ^= 1
    full.write_bytes(contents)
    with Replay(full) as replay, pytest.raises(BadReplay, match="damaged"):
        list(replay)


def test_other_files_and_versions_are_refused(full: Path) -> None:
    contents = full.read_bytes()
    for wrong, complaint in (
        (contents[:8] + struct.pack("<I", 3) + contents[12:], "format 3"),
        (b"PK" + contents, "not a replay"),
        (contents[:10], "cannot be read"),
        (contents[:12], "holds no frames"),
    ):
        full.write_bytes(wrong)
        with pytest.raises(BadReplay, match=complaint):
            Replay(full)


def test_a_block_that_unpacks_to_too_much_is_refused(
    full: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(replay_module, "LARGEST_BLOCK", 2000)
    with pytest.raises(BadReplay, match="too large"):
        Replay(full)


def test_the_format_is_what_its_description_says(full: Path) -> None:
    """Reads the file by the text at the top of the module, as another language would."""
    data = full.read_bytes()
    assert data[:12] == b"WLREPLAY\x01\x00\x00\x00"
    bodies: list[bytes] = []
    offset = 12
    while offset < len(data):
        _, size, checksum, _, _ = struct.unpack_from("<4sIIqI", data, offset)
        offset += 24
        packed = data[offset : offset + size]
        assert zlib.crc32(packed) == checksum
        bodies.append(zlib.decompress(packed))
        offset += size
    assert json.loads(bodies[0])["scene"]["kinds"][1]["name"] == "person"
    (length,) = struct.unpack_from("<I", bodies[1])
    assert length % 4 == 0
    head = json.loads(bodies[1][4 : 4 + length])
    counts = [count for _, count, _ in head["frames"]]
    entities = struct.unpack_from(f"<{sum(counts)}i", bodies[1], 4 + length)
    start = sum(counts[:50])
    assert list(entities[start : start + counts[50]]) == list(range(50 // 3, 51))
    assert head["events"][1] == [5, "born", 5, -1, "héllo"]


@pytest.mark.parametrize(
    ("change", "complaint"),
    [
        ({"entity": np.array([1, 1, 2, 3], np.int32)}, "same identity"),
        ({"kind": np.array([0, 1, 2, 0], np.int32)}, "not described"),
        ({"position": np.full((4, 3), np.nan, np.float32)}, "not finite"),
        ({"position": np.zeros((4, 3))}, "float64"),
        ({"values": np.zeros((4, 1), np.float32)}, "values"),
        ({"tick": 2}, "comes after"),
    ],
)
def test_frames_that_do_not_fit_are_refused(
    tmp_path: Path, change: dict[str, object], complaint: str
) -> None:
    with Recording(tmp_path / "x", TOWN) as recording:
        recording.add(town(3))
        good = town(4)
        assert len(good.entity) == 4
        with pytest.raises(ValueError, match=complaint):
            recording.add(dataclasses.replace(good, **change))  # type: ignore[arg-type]


def test_a_slow_viewer_skips_frames_but_hears_of_every_event() -> None:
    stream = Stream()
    assert not stream.watched
    reader, idle = stream.subscribe(), stream.subscribe()
    began = time.perf_counter()
    for tick in range(100):
        stream.publish(town(tick))
        assert time.perf_counter() - began < 5, "publishing waits for viewers"
    update = reader.next()
    assert update is not None
    assert (update.frame.tick, update.skipped) == (99, 99)
    assert [event.tick for event in update.events] == list(range(0, 100, 5))
    assert reader.next(timeout=0.01) is None
    stream.publish(town(100))
    update = reader.next()
    assert update is not None
    assert (update.frame.tick, update.skipped, len(update.events)) == (100, 0, 1)
    reader.close()
    idle.close()
    assert not stream.watched
    assert reader.next() is None


def test_publishing_does_not_wait_for_a_viewer_that_is_busy() -> None:
    stream, frames = Stream(), [town(t) for t in range(200)]
    reader = stream.subscribe()
    seen: list[int] = []
    busy = threading.Event()

    def watch() -> None:
        while update := reader.next(timeout=60):
            seen.append(update.frame.tick)
            busy.set()
            time.sleep(0.05)

    viewer = threading.Thread(target=watch, daemon=True)
    viewer.start()
    # A slow computer may start the viewer only after everything has been published.
    stream.publish(frames[0])
    assert busy.wait(60)
    began = time.perf_counter()
    for _ in range(10):
        for frame in frames:
            stream.publish(frame)
            time.sleep(0)  # let the viewer in
            # 2,000 frames would take the viewer 100 seconds.
            assert time.perf_counter() - began < 5, "publishing waits for the viewer"
    time.sleep(0.2)
    reader.close()
    viewer.join()
    assert 1 < len(seen) < 200
    assert seen[-1] == 199


def test_a_replay_is_read_without_the_simulator_or_pytorch(full: Path) -> None:
    script = """
import sys
from pathlib import Path
from worldlearner.scene import Replay
with Replay(Path(sys.argv[1])) as replay:
    print(len(replay.at(200).entity))
print(sorted({"torch", "gymnasium", "mujoco", "warp"} & sys.modules.keys()))
"""
    done = subprocess.run(
        [sys.executable, "-c", script, str(full)], capture_output=True, text=True, check=True
    )
    assert done.stdout.split("\n")[:2] == [str(201 - 200 // 3), "[]"]


ISLAND = SceneDescription(
    dimensions=3,
    seconds_per_tick=0.25,
    low=(0, 0, 0),
    high=(3, 2, 1),
    kinds=(Kind("person", (), (Value("land", 0, 1),), pictures=(("1s", "2."),), side="land"),),
    seen_from="above",
    layers=(
        Layer("ground", 3, 2, (Tile("sea", "#123456", -1), Tile("grass", "#335533"))),
        Layer("plants", 3, 2, (Tile("nothing"), Tile("tree", pictures=(("s", "s"),))), "things"),
    ),
    colors={"s": "#aa8866"},
)


def island(tick: int, *, cells: list[int] | None = None) -> SceneFrame:
    grown = [(tick + square) % 5 == 0 for square in range(6)]
    return SceneFrame(
        episode=0,
        tick=tick,
        entity=np.zeros(1, np.int32),
        kind=np.zeros(1, np.int32),
        position=np.zeros((1, 3), np.float32),
        rotation=np.array([[1, 0, 0, 0]], np.float32),
        values=np.zeros((1, 1), np.float32),
        numbers=np.zeros(0, np.float32),
        cells=np.array(cells or [0, 1, 1, 0, 1, 1, *grown], np.uint8),
    )


def test_maps_come_back_as_they_were(tmp_path: Path) -> None:
    frames = [island(tick) for tick in range(150)]
    with Recording(tmp_path / "x", ISLAND) as recording:
        for frame in frames:
            recording.add(frame)
    with Replay(tmp_path / "x") as replay:
        assert replay.description == ISLAND
        assert all(same(a, b) for a, b in zip(replay, frames, strict=True))
        assert same(replay.at(100), frames[100])


def test_maps_that_do_not_fit_are_refused() -> None:
    with pytest.raises(ValueError, match="plants has a tile that is not described"):
        island(0, cells=[0] * 11 + [2]).check(ISLAND)
    with pytest.raises(ValueError, match="expected uint8"):
        island(0, cells=[0] * 5).check(ISLAND)
    with pytest.raises(ValueError, match=r"uses \['x'\], without colors"):
        dataclasses.replace(ISLAND, kinds=(Kind("person", pictures=(("x",),)),))
    with pytest.raises(ValueError, match="rows of different lengths"):
        dataclasses.replace(ISLAND, kinds=(Kind("person", pictures=(("s", "ss"),)),))
    with pytest.raises(ValueError, match="seen from above"):
        dataclasses.replace(ISLAND, seen_from="side")
    with pytest.raises(ValueError, match="which is not one of its values"):
        Kind("person", side="land")


def test_a_value_can_only_name_kinds_that_exist() -> None:
    friend = Value("friend", of="fox")
    Kind("fox", values=(friend,))
    with pytest.raises(ValueError, match="hare: friend names a fox, but no Kind"):
        SceneDescription(2, 0.1, (0, 0, 0), (1, 1, 1), (Kind("hare", values=(friend,)),))
