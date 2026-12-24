"""Saving and loading Checkpoints, and refusing files that could run code."""

import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from . import files

if TYPE_CHECKING:  # listing Runs must not wait for PyTorch to load
    from torch import Tensor

MANIFEST = "manifest.json"
POLICY = "policy.safetensors"
RESUME = "resume.safetensors"
STATE = "state.json"


class Damaged(Exception):
    """A record is incomplete, altered, or not one of ours."""


class Untrusted(Exception):
    """A file could run code when loaded, and nobody said that it may."""


class Saved(NamedTuple):
    policy: "dict[str, Tensor]"
    """What is needed to act."""
    resume: "dict[str, Tensor]"
    """What training needs besides the policy, such as optimizer state."""
    state: dict[str, Any]
    """Plain values, such as counters and the state of random number generators."""


@dataclass(frozen=True)
class Checkpoint:
    folder: Path

    @property
    def step(self) -> int:
        return int(self.folder.name)

    @property
    def digest(self) -> str:
        """Identifies the exact contents, because the manifest holds the digest of every file."""
        return files.digest(self.folder / MANIFEST)

    def verify(self) -> None:
        """Raise `Damaged` unless every file is exactly what was saved."""
        try:
            listed: dict[str, dict[str, Any]] = files.read_json(self.folder / MANIFEST)["files"]
            if set(listed) != {POLICY, RESUME, STATE}:
                raise Damaged(f"the manifest of Checkpoint {self.step} lists the wrong files")
            for name, expected in listed.items():
                path = self.folder / name
                if path.stat().st_size != expected["bytes"]:
                    raise Damaged(f"{name} in Checkpoint {self.step} has the wrong size")
                if files.digest(path) != expected["sha256"]:
                    raise Damaged(
                        f"{name} in Checkpoint {self.step} has changed since it was saved"
                    )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise Damaged(f"Checkpoint {self.step} cannot be read: {error}") from error

    def intact(self) -> bool:
        try:
            self.verify()
        except Damaged:
            return False
        return True

    def load(self) -> Saved:
        self.verify()
        return Saved(
            load_tensors(self.folder / POLICY),
            load_tensors(self.folder / RESUME),
            files.read_json(self.folder / STATE),
        )


def save(
    parent: Path,
    step: int,
    policy: "Mapping[str, Tensor]",
    resume: "Mapping[str, Tensor]",
    state: Mapping[str, Any],
) -> Checkpoint:
    """Write a Checkpoint beside the others. Until the last line it does not exist for readers."""
    final = parent / f"{step:012d}"
    if final.exists():
        if Checkpoint(final).intact():
            raise FileExistsError(f"Checkpoint {step} is already saved")
        shutil.rmtree(final)
    partial = parent / (files.PARTIAL + final.name)
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir()
    _save_tensors(partial / POLICY, policy)
    _save_tensors(partial / RESUME, resume)
    (partial / STATE).write_text(files.to_json(dict(state)), encoding="utf-8")
    listed: dict[str, dict[str, Any]] = {}
    for name in (POLICY, RESUME, STATE):
        files.sync(partial / name)
        listed[name] = {
            "bytes": (partial / name).stat().st_size,
            "sha256": files.digest(partial / name),
        }
    files.write_json(partial / MANIFEST, {"files": listed})
    files.commit(partial, final)
    return Checkpoint(final)


def _save_tensors(path: Path, tensors: "Mapping[str, Tensor]") -> None:
    from safetensors.torch import save_file  # pyright: ignore[reportUnknownVariableType]

    # Copies, because the format has no way to say that two names share memory.
    save_file({k: t.detach().to("cpu", copy=True).contiguous() for k, t in tensors.items()}, path)


def load_tensors(path: Path, *, trusted: bool = False) -> "dict[str, Tensor]":
    """Load tensors onto the CPU.

    Only the safetensors format is accepted, since it cannot carry code. `trusted` also allows
    PyTorch's own format, which runs whatever its author put in it.
    """
    from safetensors import SafetensorError
    from safetensors.torch import load

    try:
        # Not mapped from the file, because Windows cannot replace a file that is mapped.
        return load(path.read_bytes())
    except SafetensorError as error:
        if not trusted:
            raise Untrusted(
                f"{path.name} is not a safetensors file. Other formats can run code when loaded, "
                "so they need trusted=True"
            ) from error
    import torch

    loaded: object = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path.name} does not hold a dictionary of tensors")
    tensors: dict[str, Tensor] = {}
    for name, value in loaded.items():  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError(f"{path.name} does not hold a dictionary of tensors")
        tensors[name] = value
    return tensors
