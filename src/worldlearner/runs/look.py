"""Describing in words what a world looks like, for whoever cannot see pictures."""

import string
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch

from worldlearner.core import build, make, seeds
from worldlearner.learn import make_policies, policies_by_group
from worldlearner.scene import SceneDescription, SceneFrame, Value, scene_of

from .launch import Training, opponent

MOST = 12
"""Bodies to list of one kind."""
LETTERS = string.ascii_lowercase + string.ascii_uppercase + string.digits


def look(
    name: str,
    config: Mapping[str, Any],
    within: Path,
    *,
    by: str = "",
    moments: int = 4,
    seed: int = 0,
    limit: int = 2000,
) -> str:
    """One episode, told at a few moments. `by` is "random" or a player that comes with the world,
    by default the best of them."""
    training = build(Training, config)
    env = make(name, 1, training.environment.settings, within)
    try:
        source = scene_of(env)
        if source is None:
            raise LookupError(f"{name} has no scene, so there is nothing to look at")
        blank = policies_by_group(make_policies(env.spec, training.ppo).to(env.device))
        by = by or (env.spec.scripted or ("random",))[-1]
        random = torch.Generator(env.device).manual_seed(seed)
        player = opponent(by, env, blank, env.device, random)
        source.watch([0])
        with torch.no_grad():
            ready = env.reset(seeds(seed, "look", 1).to(env.device))
            frames = [frame for _, frame in source.frames()]
            while len(frames) <= limit and not frames[-1].final:
                ready = env.step(player(ready)).ready
                # After the last frame of an episode comes the first one of the next.
                for _, frame in source.frames():
                    frames.append(frame)
                    if frame.final:
                        break
    finally:
        env.close()
    return _told(source.description, frames, by, moments)


def _told(scene: SceneDescription, frames: Sequence[SceneFrame], by: str, moments: int) -> str:
    last = len(frames) - 1
    chosen = sorted({round(last * i / max(1, moments - 1)) for i in range(max(1, moments))})
    how = "seen from above" if scene.seen_from == "above" else "seen from the side"
    how = "3D, z is up" if scene.dimensions == 3 else f"2D, {how}"
    lines = [
        f"One episode played by {by}. {how}. It shows x {scene.low[0]:g} to {scene.high[0]:g}, "
        f"y {scene.low[1]:g} to {scene.high[1]:g}, z {scene.low[2]:g} to {scene.high[2]:g}. "
        f"A second has {1 / scene.seconds_per_tick:g} ticks."
    ]
    since = 0
    for index in chosen:
        frame = frames[index]
        ending = ", the end of the episode" if frame.final else ""
        lines.append(f"\nTick {frame.tick}{ending}")
        numbers = zip(scene.numbers, frame.numbers.tolist(), strict=True)
        if scene.numbers:
            lines.append("  " + ", ".join(_said(value, number) for value, number in numbers))
        passed = [event for one in frames[since : index + 1] for event in one.events]
        if passed:
            count = Counter(event.name for event in passed)
            lines.append("  since then: " + ", ".join(f"{n} {c}x" for n, c in count.items()))
            told = [event.text for event in passed if event.text and not event.small]
            lines += [f"    {text}" for text in told[-5:]]
        since = index + 1
        lines += _bodies(scene, frame)
    if scene.layers:
        lines += _map(scene, frames[-1])
    return "\n".join(lines)


def _bodies(scene: SceneDescription, frame: SceneFrame) -> list[str]:
    lines: list[str] = []
    kinds = cast("list[int]", frame.kind.tolist())
    for number, kind in enumerate(scene.kinds):
        rows = [row for row, k in enumerate(kinds) if k == number]
        if not rows:
            continue
        lines.append(f"  {kind.name}, {len(rows)}:")
        for row in rows[:MOST]:
            x, y, z = cast("list[float]", frame.position[row].tolist())
            given = cast("list[float]", frame.values[row].tolist())
            about = ", ".join(_said(v, g) for v, g in zip(kind.values, given, strict=False))
            lines.append(f"    ({x:.2f}, {y:.2f}, {z:.2f})" + (f" {about}" if about else ""))
        if len(rows) > MOST:
            lines.append(f"    and {len(rows) - MOST} more")
    return lines


def _said(value: Value, number: float) -> str:
    known = value.options
    if value.of:
        return f"{value.name} {'nobody' if number < 0 else f'number {number:.0f}'}"
    if known and 0 <= round(number) < len(known):
        return f"{value.name} {known[round(number)]}"
    return f"{value.name} {number:.4g}"


def _map(scene: SceneDescription, frame: SceneFrame) -> list[str]:
    """Each layer at the end, with a letter for each tile."""
    lines: list[str] = []
    begin = 0
    for layer in scene.layers:
        size = layer.rows * layer.columns
        cells = cast("list[int]", frame.cells[begin : begin + size].tolist())
        begin += size
        present = sorted(set(cells))
        if len(present) < 2 or len(layer.tiles) > len(LETTERS):
            continue
        legend = ", ".join(f"{LETTERS[tile]} {layer.tiles[tile].name}" for tile in present)
        lines.append(f"\nThe layer {layer.name} at the end: {legend}")
        for row in range(layer.rows):
            across = cells[row * layer.columns : (row + 1) * layer.columns]
            lines.append("  " + "".join(LETTERS[tile] for tile in across))
    return lines
