"""Complete settings by the name `wl train` takes: those that come along, and world folders.

A world folder holds `world.py` with the rules and `training.json` with the settings to learn them.
"""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

CODE, TRAINING = "world.py", "training.json"
_NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")

PRESETS: dict[str, dict[str, Any]] = {
    # The PPO settings are the tuned ones for CartPole-v1 from RL Baselines3 Zoo.
    "cartpole": {
        "environment": {
            "name": "worldlearner.adapters.gymnasium:gym",
            "worlds": 8,
            "settings": {"id": "CartPole-v1"},
        },
        "steps": 100_000,
        "checkpoint_every": 20_000,
        "ppo": {
            "ticks": 32,
            "epochs": 20,
            "batches": 1,
            "rate": 1e-3,
            "discount": 0.98,
            "smoothing": 0.8,
            "clip": 0.2,
        },
    },
}


def is_world(name: str, within: Path) -> bool:
    folder = within / name
    return bool(_NAME.fullmatch(name)) and all((folder / f).is_file() for f in (CODE, TRAINING))


def worlds(within: Path) -> list[str]:
    """The world folders in `within`."""
    return sorted(p.name for p in within.iterdir() if is_world(p.name, within))


def config(name: str, within: Path) -> dict[str, Any]:
    """A fresh copy of the settings, with the name of the environment filled in."""
    if name in PRESETS:
        return json.loads(json.dumps(PRESETS[name]))
    if not is_world(name, within):
        known = ", ".join([*PRESETS, *worlds(within)])
        raise LookupError(f"there is no world {name} here, only {known}. `wl new {name}` makes one")
    try:
        given: object = json.loads((within / name / TRAINING).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{name}/{TRAINING}: {error}") from error
    if not isinstance(given, dict):
        raise ValueError(f"{name}/{TRAINING} must hold a JSON object")
    settings = cast("dict[str, Any]", given)
    place = settings.setdefault("environment", {})
    # Always the folder's own name, so that a copied folder does not train the original.
    if isinstance(place, dict):
        place["name"] = name
    return settings


def changed(config: Mapping[str, Any], changes: Mapping[str, Any]) -> dict[str, Any]:
    """A copy with changes such as `{"ppo.rate": 0.001}`. Whether they fit is checked later."""
    copied: dict[str, Any] = json.loads(json.dumps(config))
    for path, value in changes.items():
        *parents, name = path.split(".")
        place = copied
        for parent in parents:
            inner = place.setdefault(parent, {})
            if not isinstance(inner, dict):
                raise ValueError(f"{path}: {parent} is a single value, not a group")
            place = cast("dict[str, Any]", inner)
        place[name] = value
    return copied


def free_name(name: str) -> str:
    """Check a name for a new world."""
    if not _NAME.fullmatch(name) or name in PRESETS:
        raise ValueError(
            f"{name!r} cannot be the name of a world: use small letters, digits and _, "
            "starting with a letter"
        )
    return name
