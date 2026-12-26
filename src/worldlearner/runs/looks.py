"""The 3D models that a person has, and which of them a world wears.

Models are GLB files in the folder `models`, beside the worlds or in one of them. They belong to
whoever watches: no rule depends on them, and no Run keeps them. A world without them shows shapes.
"""

import json
import re
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from . import files

FOLDER, LOOKS = "models", "looks.json"
MOST = 64 * 2**20
"""Bytes of a model."""
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{0,59}")
_READ = {
    "KHR_draco_mesh_compression": "Draco compression",
    "EXT_meshopt_compression": "meshopt compression",
    "KHR_texture_basisu": "Basis textures",
}
"""What the Studio cannot unpack."""


def models(within: Path, world: str = "") -> dict[str, Path]:
    """The file of each model by its name. Those of the world itself come before the others."""
    found: dict[str, Path] = {}
    for folder in (within / FOLDER, *([within / world / FOLDER] if world else [])):
        for path in sorted(folder.glob("*.glb")):
            if _NAME.fullmatch(path.stem):
                found[path.stem] = path
    return found


def versions(within: Path, world: str) -> dict[str, str]:
    """Something for each model that changes whenever its file does."""
    found: dict[str, str] = {}
    for name, path in models(within, world).items():
        try:
            about = path.stat()
        except FileNotFoundError:  # it is just being replaced
            continue
        found[name] = f"{about.st_mtime_ns:x}-{about.st_size:x}"
    return found


def add(within: Path, name: str, content: bytes) -> str:
    """Keep a model for all worlds, and return its name."""
    name = re.sub(r"[^A-Za-z0-9_\-]+", "_", name.removesuffix(".glb")).strip("_-")[:60]
    if not _NAME.fullmatch(name):
        raise ValueError("a model needs a name of letters and digits")
    check(content)
    folder = within / FOLDER
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.glb"
    if path.exists() and path.read_bytes() != content:
        raise FileExistsError(f"there is another model called {name}. Rename the file first")
    partial = path.with_name(files.PARTIAL + path.name)
    partial.write_bytes(content)
    files.commit(partial, path)
    return name


def check(content: bytes) -> None:
    """Refuse what the Studio could not show, and say what to do about it."""
    if len(content) > MOST:
        raise ValueError(f"a model can have {MOST // 2**20} MB at most")
    if content[:4] != b"glTF":
        raise ValueError("this is not a GLB file. Most 3D programs can export one (glTF binary)")
    try:
        _, version, _, size, kind = struct.unpack_from("<4sIII4s", content)
        head = cast("dict[str, Any]", json.loads(content[20 : 20 + size]))
        if version != 2 or kind != b"JSON":
            raise ValueError
        parts = [*head.get("buffers", ()), *head.get("images", ())]
        outside = [
            part["uri"] for part in parts if not part.get("uri", "data:").startswith("data:")
        ]
        needs = head.get("extensionsRequired", ())
        empty = not head.get("meshes")
    except (ValueError, struct.error, AttributeError, TypeError) as error:
        raise ValueError("this GLB file is damaged, or has another version than 2") from error
    if outside:
        raise ValueError(f"the model needs {outside[0]}. Export it as one file, with everything in")
    if unread := [_READ[name] for name in needs if name in _READ]:
        raise ValueError(f"the Studio cannot read {unread[0]}. Export the model without it")
    if empty:
        raise ValueError("there is nothing to see in this model")


def worn(folder: Path) -> dict[str, dict[str, Any]]:
    """What a person chose for the kinds of a world, instead of what its code says."""
    path = folder / LOOKS
    if not path.exists():
        return {}
    try:
        return {kind: _look(look) for kind, look in files.read_json(path).items()}
    except (ValueError, AttributeError) as error:
        raise ValueError(f"{folder.name}/{LOOKS}: {error}") from error


def wear(folder: Path, kind: str, look: Mapping[str, Any] | None) -> None:
    """Choose a model for a kind, or go back to what the world says itself."""
    chosen = worn(folder)
    if look is None:
        chosen.pop(kind, None)
    else:
        chosen[kind] = _look(look)
    files.write_json(folder / LOOKS, chosen)


def _look(given: Mapping[str, Any]) -> dict[str, Any]:
    """`model` without a name means the shapes. `scale` is 1 if it is as high as they are, `turn`
    is in degrees to the left, and `up` in metres."""
    look = {"model": given.get("model", "")}
    if not isinstance(look["model"], str) or (look["model"] and not _NAME.fullmatch(look["model"])):
        raise ValueError(f"{look['model']!r} is not the name of a model")
    for name, usual, low, high in (
        ("scale", 1.0, 0.001, 1000.0),
        ("turn", 0.0, -360.0, 360.0),
        ("up", 0.0, -1000.0, 1000.0),
    ):
        value = given.get(name, usual)
        if (
            not isinstance(value, int | float)
            or isinstance(value, bool)
            or not low <= value <= high
        ):
            raise ValueError(f"{name} must be a number from {low:g} to {high:g}")
        look[name] = float(value)
    return look
