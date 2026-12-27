import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from worldlearner.scene import Kind, Memory, Past, Recording, SceneDescription, SceneFrame, Value

NAMES = ("Ada", "Bram", "Cedra", "Doran", "Edda")
PERSON = Kind(
    "person",
    values=(
        Value("side", 0, 2),
        Value("name", 0, 5, NAMES),
        Value("family", 0, 2, ("Stone", "Reed")),
        Value("child of", of="person"),
        Value("and of", of="person"),
        Value("married to", of="person"),
    ),
    side="side",
    past=Past(parents=("child of", "and of"), partner="married to"),
)
REALM = Kind(
    "realm",
    values=(Value("led by", of="person"), Value("people", 0, 100)),
    past=Past(leader="led by", size="people"),
)
TOWN = SceneDescription(3, 0.5, (0, 0, 0), (9, 9, 1), (PERSON, REALM, Kind("cloud")))


def frame(tick: int, people: dict[int, list[int]], led: int = 0, episode: int = 0) -> SceneFrame:
    """`people` has the side, name, family, parents and partner of each entity."""
    rows = [*people.values(), [led, len(people), 0, 0, 0, 0], [0] * 6]
    return SceneFrame(
        episode,
        tick,
        np.array([*people, 1000, 2000], np.int32),
        np.array([0] * len(people) + [1, 2], np.int32),
        np.zeros((len(rows), 3), np.float32),
        np.tile(np.array([1, 0, 0, 0], np.float32), (len(rows), 1)),
        np.array(rows, np.float32),
        np.zeros(0, np.float32),
    )


ADA, BRAM = [1, 0, 0, -1, -1, -1], [2, 1, 1, -1, -1, -1]


def new(memory: Memory, frame: SceneFrame) -> dict[str, Any]:
    memory.add(frame)
    memory.add(frame)
    return memory.news()


def test_whoever_is_gone_is_remembered_with_parents_and_partners() -> None:
    memory = Memory(TOWN)
    first = new(memory, frame(0, {10: ADA, 11: BRAM}, led=10))
    assert [body[2] for body in first["bodies"]] == ["Ada Stone", "Bram Reed", "realm"]
    assert new(memory, frame(1, {10: ADA, 11: BRAM}, led=10)) == {}
    wed = {10: [1, 0, 0, -1, -1, 11], 11: [1, 1, 1, -1, -1, 10]}
    assert [body[0] for body in new(memory, frame(2, wed, led=10))["bodies"]] == [10, 11]
    child = [1, 2, 0, 10, 11, -1]
    memory.add(frame(3, {**wed, 12: child}, led=10))
    # Its father dies, so nobody names him any more.
    memory.add(frame(5, {10: ADA, 12: [1, 2, 0, 10, -1, -1]}, led=12))
    bodies = {body[0]: body for body in memory.keep()["bodies"]}
    assert bodies[11] == [11, 0, "Bram Reed", 1, 0, 5, [], [[2, 10]], []]
    assert bodies[12] == [12, 0, "Cedra Stone", 1, 3, -1, [10, 11], [], []]
    assert bodies[1000][8] == [[0, 10], [5, 12]]
    assert 2000 not in bodies
    # Two ticks are a second.
    assert memory.keep()["sizes"] == [[0, [[1000, 2]]], [2, [[1000, 2]]], [5, [[1000, 2]]]]


def test_what_is_kept_goes_on_and_a_new_episode_forgets() -> None:
    memory = Memory(TOWN)
    memory.add(frame(4, {10: ADA, 11: BRAM}))
    again = Memory(TOWN, memory.keep())
    news = new(again, frame(5, {11: BRAM}))
    # Those who are still there are nothing new, and who is missing is gone.
    assert news == {"bodies": [[10, 0, "Ada Stone", 1, 4, 5, [], [], []]]}
    fresh = new(again, frame(0, {10: BRAM}, episode=1))
    assert fresh["fresh"] and len(again.keep()["bodies"]) == 2


def test_only_so_much_is_remembered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("worldlearner.scene.past.REMEMBERED", 20)
    monkeypatch.setattr("worldlearner.scene.past.SAMPLES", 10)
    memory = Memory(TOWN)
    for tick in range(200):
        memory.add(frame(tick, {tick: ADA, 500: BRAM}))
    kept = memory.keep()
    names = [body[0] for body in kept["bodies"]]
    assert len(names) <= 20 and {198, 199, 500} <= {*names} and 0 not in names
    ticks = [tick for tick, _ in kept["sizes"]]
    assert len(ticks) <= 10 and ticks[0] == 0 and ticks[-1] > 150


def test_it_can_be_kept_while_it_grows() -> None:
    memory, over = Memory(TOWN), threading.Event()

    def grow() -> None:
        for tick in range(400):
            memory.add(frame(tick, {tick + k: ADA for k in range(5)}))
        over.set()

    thread = threading.Thread(target=grow)
    thread.start()
    while not over.is_set():
        memory.keep()
    thread.join()
    assert len(memory.keep()["bodies"]) == 405


def test_a_recording_holds_what_is_new_in_each_block(tmp_path: Path) -> None:
    import json
    import struct
    import zlib

    path = tmp_path / "town.wlreplay"
    with Recording(path, TOWN, together=2) as recording:
        for tick, people in enumerate([{10: ADA}, {10: ADA, 11: BRAM}, {11: BRAM}, {11: BRAM}]):
            recording.add(frame(tick, people))
    data, at, parts = path.read_bytes(), 12, list[Any]()
    while at < len(data):
        kind, size, *_ = struct.unpack_from("<4sIIqI", data, at)
        body = zlib.decompress(data[at + 24 : at + 24 + size])
        if kind == b"TICK":
            (length,) = struct.unpack_from("<I", body)
            parts.append(json.loads(body[4 : 4 + length]).get("past"))
        at += 24 + size
    first, second = parts
    assert [body[0] for body in first["bodies"]] == [10, 1000, 11]
    assert [(body[0], body[5]) for body in second["bodies"]] == [(10, 2)]
    assert SceneDescription.from_json(json.loads(json.dumps(TOWN.to_json()))) == TOWN


def test_what_to_remember_has_to_exist() -> None:
    with pytest.raises(ValueError, match="father"):
        Kind("person", values=(Value("father"),), past=Past(parents=("father",)))
    with pytest.raises(ValueError, match="led by"):
        Kind("realm", values=(Value("led by"),), past=Past(leader="led by"))
    with pytest.raises(ValueError, match="people"):
        Kind("realm", past=Past(size="people"))
