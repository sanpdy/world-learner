"""A rover that finds a lamp with its camera, in a game made with Godot.

The game is in the folder `game`, and what the rover sees, does and earns in `game/connection.gd`.
Set the environment variable GODOT to where Godot 4.8 is, then `wl train rover` in this folder.
"""

from pathlib import Path

from worldlearner.adapters.engine import EngineEnv, godot


def make(worlds: int) -> EngineEnv:
    return godot(worlds, Path(__file__).parent / "game")
