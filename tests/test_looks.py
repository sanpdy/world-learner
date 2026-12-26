"""3D models: which file each kind wears, and that nothing depends on them."""

import json
import struct
from pathlib import Path
from typing import Any

import pytest

from worldlearner.runs import looks
from worldlearner.scene import Kind, Model, SceneDescription, Shape


def glb(**changes: Any) -> bytes:
    """The smallest file that is a model: one triangle."""
    points = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    head = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(points)}],
        "bufferViews": [{"buffer": 0, "byteLength": len(points)}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [1, 1, 0],
            }
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": [{"mesh": 0, "name": "body"}],
        "scenes": [{"nodes": [0]}],
        **changes,
    }
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 4)
    size = 12 + 8 + len(text) + 8 + len(points)
    return (
        struct.pack("<4sII", b"glTF", 2, size)
        + struct.pack("<I4s", len(text), b"JSON")
        + text
        + struct.pack("<I4s", len(points), b"BIN\0")
        + points
    )


def test_models_of_a_world_come_before_those_for_all(tmp_path: Path) -> None:
    assert looks.models(tmp_path, "game") == {}
    assert looks.add(tmp_path, "My tree!.glb", glb()) == "My_tree"
    assert looks.add(tmp_path, "My tree!.glb", glb()) == "My_tree"  # the same once more
    with pytest.raises(FileExistsError, match="another model"):
        looks.add(tmp_path, "My_tree", glb(scene=0))
    own = tmp_path / "game" / "models" / "My_tree.glb"
    own.parent.mkdir(parents=True)
    own.write_bytes(glb())
    assert looks.models(tmp_path)["My_tree"] != own
    assert looks.models(tmp_path, "game")["My_tree"] == own
    before = looks.versions(tmp_path, "game")
    own.write_bytes(glb(scene=0))
    assert looks.versions(tmp_path, "game") != before


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"nothing", "not a GLB file"),
        (glb()[:40], "damaged"),
        (glb(meshes=[]), "nothing to see"),
        (glb(buffers=[{"uri": "more.bin", "byteLength": 1}]), r"needs more\.bin"),
        (glb(extensionsRequired=["KHR_draco_mesh_compression"]), "Draco"),
        (glb(extensionsRequired=["EXT_meshopt_compression"]), "meshopt"),
    ],
)
def test_files_that_cannot_be_shown_are_refused(
    tmp_path: Path, content: bytes, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        looks.add(tmp_path, "thing", content)
    assert looks.models(tmp_path) == {}


def test_what_a_person_chose_is_kept(tmp_path: Path) -> None:
    looks.wear(tmp_path, "tree", {"model": "oak", "turn": 90})
    looks.wear(tmp_path, "rock", {"model": ""})
    chosen = {"model": "oak", "scale": 1.0, "turn": 90.0, "up": 0.0}
    assert looks.worn(tmp_path)["tree"] == chosen
    looks.wear(tmp_path, "rock", None)
    assert list(looks.worn(tmp_path)) == ["tree"]
    for wrong in ({"model": "../x"}, {"model": "oak", "scale": 0}, {"model": "oak", "up": "high"}):
        with pytest.raises(ValueError, match=r"name of a model|must be a number"):
            looks.wear(tmp_path, "tree", wrong)
    assert looks.worn(tmp_path)["tree"] == chosen


def test_a_scene_names_its_models_and_its_ground() -> None:
    ball = (Shape("sphere", (0.5,)),)
    scene = SceneDescription(
        dimensions=3,
        seconds_per_tick=0.1,
        low=(0, 0, 0),
        high=(1, 1, 1),
        kinds=(Kind("a", ball, model=Model("oak", "leaves", 2, 0.5, (1, 2, 3))), Kind("b", ball)),
        ground="grass",
    )
    back = SceneDescription.from_json(scene.to_json())
    assert back == scene
    old: dict[str, Any] = json.loads(json.dumps(scene.to_json()))
    assert SceneDescription.from_json(old) == scene
    del old["ground"]
    for kind in old["kinds"]:
        del kind["model"]
    before = SceneDescription.from_json(old)
    assert before.ground == "tiles"
    assert before.kinds[0].model is None
