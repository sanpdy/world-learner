"""Worlds that were saved while they went on live, so that somebody can come back to them.

Each is a folder that needs nothing but the Run of its agents, if they learned:

    save.json          whose world it is, how it stood, and a small picture
    history.json       what had happened until then, in words, and who was there
    state.safetensors  everything the world remembers
    source/            its code as it was. With a Run, that one has it
"""

import json
import re
import secrets
import shutil
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from . import files
from .checkpoints import Damaged, load_tensors, save_tensors

if TYPE_CHECKING:
    from torch import Tensor

FOLDER = ".saved"
FORMAT = 1
ABOUT, HISTORY, STATE, SOURCE = "save.json", "history.json", "state.safetensors", "source"
LEFT = 5
"""How many worlds that were only left, and not saved by somebody, to keep for each world."""
PICTURE, LARGEST_PICTURE = "data:image/jpeg;base64,", 200_000
_ID = re.compile(r"\d{8}-\d{6}-[a-z0-9_]+-[0-9a-f]{6}")


class SavedWorld(NamedTuple):
    about: dict[str, Any]
    history: list[list[Any]]
    state: "dict[str, Tensor]"
    source: Path
    past: dict[str, Any]
    """Who was there, as in `worldlearner.scene.Memory.keep`."""


def new_id(world: str) -> str:
    plain = re.sub(r"[^a-z0-9_]+", "_", world.lower())[-40:]
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{plain}-{secrets.token_hex(3)}"


def read_code(folder: Path) -> dict[str, bytes]:
    """The code of a world, before anybody changes it."""
    found: dict[str, bytes] = {}
    for path in sorted(folder.rglob("*")):
        parts = path.relative_to(folder).parts
        hidden = any(part.startswith(".") or part in ("__pycache__", "runs") for part in parts)
        if path.is_file() and not hidden and path.suffix != ".glb":
            found["/".join((folder.name, *parts))] = path.read_bytes()
    return found


def write(
    root: Path,
    name: str,
    about: Mapping[str, Any],
    history: Iterable[Sequence[Any]],
    state: "Mapping[str, Tensor]",
    code: Mapping[str, bytes],
    past: Mapping[str, Any] | None = None,
) -> None:
    """Save a world as `name`, from `new_id`. Until the last line it does not exist for readers."""
    final = _folder(root, name)
    if final.exists():
        raise FileExistsError(f"{name} is already saved")
    picture = str(about.get("picture", ""))
    if not picture.startswith(PICTURE) or len(picture) > LARGEST_PICTURE:
        picture = ""
    created = datetime.now(UTC).isoformat(timespec="milliseconds")
    head = {**about, "format": FORMAT, "id": name, "created": created, "picture": picture}
    partial = final.with_name(files.PARTIAL + name)
    partial.mkdir(parents=True)
    try:
        (partial / ABOUT).write_text(files.to_json(head), encoding="utf-8")
        told = {"events": [*map(list, history)], "past": past or {}}
        # On one line, because it can be long and nobody reads it.
        text = json.dumps(told, ensure_ascii=False, allow_nan=False)
        (partial / HISTORY).write_text(text, encoding="utf-8")
        save_tensors(partial / STATE, state)
        for place, content in code.items():
            path = partial / SOURCE / place
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        for path in partial.rglob("*"):
            files.sync_folder(path) if path.is_dir() else files.sync(path)
        files.commit(partial, final)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


def entries(root: Path) -> list[dict[str, Any]]:
    """All that can be read, the newest first."""
    found: list[dict[str, Any]] = []
    for path in sorted((root / FOLDER).glob(f"[0-9]*/{ABOUT}"), reverse=True):
        try:
            about = files.read_json(path)
        except (OSError, ValueError):
            continue
        if about.get("id") == path.parent.name:
            found.append(about)
    return found


def load(root: Path, name: str) -> SavedWorld:
    folder = _existing(root, name)
    try:
        about = files.read_json(folder / ABOUT)
        if about["format"] > FORMAT:
            raise Damaged(f"{name} was saved by a newer version of WorldLearner")
        told = files.read_json(folder / HISTORY)
        state = load_tensors(folder / STATE)
        return SavedWorld(about, told["events"], state, folder / SOURCE, told.get("past", {}))
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Damaged(f"{name} cannot be read: {error}") from error


def remove(root: Path, name: str) -> None:
    folder = _existing(root, name)
    # Under another name first, so that nobody ever finds half of it.
    gone = folder.with_name(files.PARTIAL + name)
    folder.replace(gone)
    shutil.rmtree(gone, ignore_errors=True)


def tidy(root: Path, name: str) -> None:
    """After somebody left the world `name`: forget how they left it before, and older ones."""
    left = [one for one in entries(root) if one.get("left")]
    mine = next(one for one in left if one["id"] == name)
    others = [one for one in left if one["world"] == mine["world"] and one["id"] != name]
    earlier = [one for one in others if one["life"] == mine["life"]]
    for one in earlier + [o for o in others if o not in earlier][LEFT - 1 :]:
        remove(root, one["id"])


def _folder(root: Path, name: str) -> Path:
    if not _ID.fullmatch(name):
        raise LookupError(f"there is no saved world {name}")
    return root / FOLDER / name


def _existing(root: Path, name: str) -> Path:
    folder = _folder(root, name)
    if not (folder / ABOUT).is_file():
        raise LookupError(f"there is no saved world {name}")
    return folder
