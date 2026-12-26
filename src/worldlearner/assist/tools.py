"""The tools of an assistant. Most are `wl` commands, so what it does can be repeated by hand.

It can write only into folders of worlds. But a world is a program: checking or training one runs
its code, with all the rights of whoever started this.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple, cast

from worldlearner import runs
from worldlearner.kit import templates
from worldlearner.runs import experiment, presets
from worldlearner.runs.jobs import Jobs, Refused

ABOUT = """WorldLearner makes worlds and trains agents in them. A world is a folder with world.py, \
which holds the rules, and training.json, which says how to learn them.

How to make a good one from an idea:
1. Read guide once. Then new_world, from the template that is most like the idea, and read_file.
2. Change a little at a time with edit_file, and run check after each change until it finds nothing.
3. test plays without training. The scripted players should do better than random ones, episodes \
should end for the reasons you intended, and nothing should run away or die out. look tells you \
where everything is.
4. train for a short time first, then watch progress. evaluate says what happens in an episode, \
and not only what it pays: a good return can hide a dull or broken world.
5. try_values compares settings. Only then train for long.
The person can watch everything in the Studio meanwhile. Say honestly what you saw and what not."""

PATIENCE = 600.0
"""Seconds until a command is given up."""
LONGEST = 60_000
"""Letters of an answer."""
_FILE = re.compile(r"[A-Za-z0-9_]+\.(py|json|txt)")


class Tool(NamedTuple):
    name: str
    about: str
    takes: Mapping[str, Mapping[str, Any]]
    """The JSON schema of each argument. Those without a default are required."""
    do: Callable[..., str]
    changes: bool = False
    """Whether it changes files or starts something."""

    @property
    def schema(self) -> dict[str, Any]:
        needed = [name for name, about in self.takes.items() if "default" not in about]
        return {
            "type": "object",
            "properties": {name: dict(about) for name, about in self.takes.items()},
            "required": needed,
            "additionalProperties": False,
        }


_KINDS: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "object": (dict,),
}


def _text(about: str, **more: Any) -> dict[str, Any]:
    return {"type": "string", "description": about, **more}


def _number(about: str, default: int) -> dict[str, Any]:
    return {"type": "integer", "description": about, "default": default}


_WORLD = _text("the name of its folder")
_CHANGES: dict[str, Any] = {
    "type": "object",
    "description": 'settings to change for this only, such as {"ppo.rate": 0.0003, "steps": '
    '200000, "environment.settings.speed": 2}',
    "default": {},
}
_RUN = _text("its id, its name, or last", default="last")


class Toolbox:
    """`within` holds the folders of worlds, and `root` the Runs."""

    def __init__(self, within: Path, root: Path) -> None:
        self._within, self._root = within.absolute(), root.absolute()
        self._jobs = Jobs(self._root, self._within)
        found = [
            Tool("guide", "How worlds are made, on one page.", {}, self._guide),
            Tool("worlds", "The worlds here, and the templates to start from.", {}, self._worlds),
            Tool(
                "new_world",
                "Make a world from a template. It runs and trains right away.",
                {
                    "name": _text("small letters, digits and _"),
                    "template": _text(
                        "what to start from",
                        enum=list(templates.TEMPLATES),
                    ),
                },
                self._new,
                True,
            ),
            Tool(
                "read_file",
                "Read a file of a world.",
                {"world": _WORLD, "file": _text("its name", default=presets.CODE)},
                self._read,
            ),
            Tool(
                "edit_file",
                "Replace a piece of a file of a world. The old text must be there exactly once.",
                {
                    "world": _WORLD,
                    "file": _text("its name", default=presets.CODE),
                    "old": _text("the text to replace"),
                    "new": _text("what to put there"),
                },
                self._edit,
                True,
            ),
            Tool(
                "write_file",
                "Write a whole file of a world. What was there before is kept in the folder "
                ".before, beside the Runs.",
                {
                    "world": _WORLD,
                    "file": _text("its name", default=presets.CODE),
                    "text": _text("everything that it holds"),
                },
                self._write,
                True,
            ),
            Tool(
                "check",
                "Look for mistakes in a world. Each comes with the tick and the line.",
                {"world": _WORLD},
                self._check,
            ),
            Tool(
                "test",
                "Play a world without training, at random and with its scripted players: what they "
                "earn, what happens, how its numbers change, and who beats whom.",
                {
                    "world": _WORLD,
                    "episodes": _number("how many", 100),
                    "changes": _CHANGES,
                },
                self._test,
            ),
            Tool(
                "look",
                "What an episode looks like, in words: where everything is at a few moments.",
                {
                    "world": _WORLD,
                    "by": _text("random or a scripted player. By default the best", default=""),
                    "moments": _number("how many", 4),
                    "changes": _CHANGES,
                },
                self._look,
            ),
            Tool(
                "settings",
                "All settings of a world and how it learns, with their values.",
                {"world": _WORLD},
                self._settings,
            ),
            Tool(
                "train",
                "Start training a world. It goes on in the background; see progress.",
                {
                    "world": _WORLD,
                    "name": _text("what to call the Run", default=""),
                    "changes": _CHANGES,
                    "seed": _number("of its random numbers", 0),
                },
                self._train,
                True,
            ),
            Tool(
                "progress",
                "The newest Runs, or how one of them is doing.",
                {"run": _text("its id, its name, or last. By default a list", default="")},
                self._progress,
            ),
            Tool(
                "stop",
                "Ask a Run to save and stop. It can be continued.",
                {"run": _RUN},
                self._stop,
                True,
            ),
            Tool(
                "evaluate",
                "Measure what a Run learned, next to acting at random, and what happens in an "
                "episode. It uses the rules that the Run learned, not later edits.",
                {
                    "run": _RUN,
                    "episodes": _number("how many", 100),
                    "against": _text(
                        "for rivals: random, a scripted player, or RUN@STEP", default=""
                    ),
                },
                self._evaluate,
            ),
            Tool(
                "try_values",
                "An experiment: train a world with every combination of some values, one after "
                "another in the background, and rank them. See tried.",
                {
                    "world": _WORLD,
                    "vary": {
                        "type": "object",
                        "description": 'the values of each setting, such as {"ppo.rate": [0.001, '
                        "0.0003]}",
                    },
                    "seeds": _number("Runs with each combination. One can be luck", 2),
                    "changes": _CHANGES,
                },
                self._try,
                True,
            ),
            Tool(
                "tried",
                "What an experiment found, or a list of all of them.",
                {"experiment": _text("its id, or last. By default a list", default="")},
                self._tried,
            ),
        ]
        self.tools = {tool.name: tool for tool in found}

    def use(self, name: str, given: Mapping[str, Any]) -> tuple[str, bool]:
        """Use a tool. Returns what it says, and whether that worked."""
        if name not in self.tools:
            return f"there is no tool {name}, only {', '.join(self.tools)}", False
        tool = self.tools[name]
        try:
            said = tool.do(**_complete(tool, given))
        except (LookupError, ValueError, OSError, Refused, runs.Damaged, runs.Unavailable) as error:
            return str(error.args[-1] if error.args else error), False
        if len(said) > LONGEST:
            said = f"{said[:LONGEST]}\n... and {len(said) - LONGEST:,} more letters"
        return said, True

    def _wl(self, *command: str) -> str:
        """What a `wl` command prints. Worlds run in a process of their own, so that one that fails
        or hangs does no harm here."""
        if command[0] in ("stop", "evaluate", "tried"):
            command = (*command, f"--root={self._root}")
        try:
            done = subprocess.run(
                [sys.executable, "-m", "worldlearner", *command],
                cwd=self._within,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "PYTHONUTF8": "1"},
                timeout=PATIENCE,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
        except subprocess.TimeoutExpired:
            raise ValueError(f"it took more than {PATIENCE:.0f} seconds, so it was ended") from None
        said = done.stdout.strip()
        if done.returncode:
            wrong = done.stderr.strip().removeprefix("wl: ")
            raise ValueError("\n".join(part for part in (said, wrong) if part))
        return said

    def _known(self, world: str) -> str:
        if not presets.is_world(world, self._within):
            known = ", ".join(presets.worlds(self._within)) or "none yet"
            raise LookupError(f"there is no world {world}. There are: {known}")
        return world

    def _file(self, world: str, file: str) -> Path:
        if not _FILE.fullmatch(file):
            raise ValueError(f"{file!r} is not the name of a .py, .json or .txt file of a world")
        path = self._within / self._known(world) / file
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError(f"{world}/{file} is a link to somewhere else")
        return path

    def _guide(self) -> str:
        return templates.guide()

    def _worlds(self) -> str:
        mine = presets.worlds(self._within)
        lines = [f"Worlds in {self._within}:"]
        for world in mine:
            kept = sorted(p.name for p in (self._within / world).iterdir() if p.is_file())
            lines.append(f"  {world}: {', '.join(kept)}")
        if not mine:
            lines.append("  none yet")
        lines.append("Templates:")
        lines += [f"  {name}: {about}" for name, about in templates.TEMPLATES.items()]
        return "\n".join(lines)

    def _new(self, name: str, template: str) -> str:
        if template not in templates.TEMPLATES:
            raise LookupError(f"there is no template {template}")
        folder = self._within / presets.free_name(name)
        templates.copy(template, folder)
        return f"{folder} holds {', '.join(sorted(path.name for path in folder.iterdir()))}"

    def _read(self, world: str, file: str) -> str:
        return self._file(world, file).read_text("utf-8")

    def _edit(self, world: str, file: str, old: str, new: str) -> str:
        path = self._file(world, file)
        text = path.read_text("utf-8")
        if (found := text.count(old) if old else 0) != 1:
            raise ValueError(f"the old text is there {found} times, and must be there once")
        self._keep(path)
        path.write_text(text.replace(old, new), "utf-8")
        return f"{world}/{file} is changed"

    def _write(self, world: str, file: str, text: str) -> str:
        path = self._file(world, file)
        if path.suffix == ".json":
            json.loads(text)
        self._keep(path)
        path.write_text(text, "utf-8")
        return f"{world}/{file} is written"

    def _keep(self, path: Path) -> None:
        """Keep what a file holds now, so that nothing a person wrote is ever lost."""
        if path.exists():
            folder = self._root / ".before" / path.parent.name
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{path.name}")

    def _check(self, world: str) -> str:
        return self._wl("check", self._known(world))

    def _settings(self, world: str) -> str:
        return self._wl("train", self._known(world), "--show")

    def _test(self, world: str, episodes: int, changes: Mapping[str, Any]) -> str:
        return self._wl("test", self._known(world), f"--episodes={episodes}", *_set(changes))

    def _look(self, world: str, by: str, moments: int, changes: Mapping[str, Any]) -> str:
        how = f"--by={by}", f"--moments={moments}"
        return self._wl("look", self._known(world), *how, *_set(changes))

    def _stop(self, run: str) -> str:
        return self._wl("stop", _one(run)) or "it will stop after this update"

    def _evaluate(self, run: str, episodes: int, against: str) -> str:
        how = f"--episodes={episodes}", f"--against={against}"
        return self._wl("evaluate", _one(run), *how)

    def _tried(self, experiment: str) -> str:
        return self._wl("tried", *([_one(experiment)] if experiment else []))

    def _train(self, world: str, name: str, changes: Mapping[str, Any], seed: int) -> str:
        run = self._jobs.train(self._known(world), changes, name or None, seed)
        return f"{run} is training in the background"

    def _progress(self, run: str) -> str:
        found = runs.entries(self._root)
        if not run:
            lines = [f"{e.id}: {e.status} at step {e.step:,}, in {e.world}" for e in found[:20]]
            return "\n".join(lines) or "there are no Runs yet"
        chosen = found[:1] if run == "last" else [e for e in found if run in (e.id, e.name)]
        if not chosen:
            raise LookupError(f"there is no Run {run}")
        entry, one = chosen[0], runs.Run(self._root / chosen[0].id)
        rows = one.metrics()
        lines = [f"{entry.id}: {entry.status}, step {entry.step:,} of {one.config['steps']:,}"]
        lines += [str(event["error"]) for event in one.events()[-1:] if event.get("error")]
        names = [name for name in (rows[-1].values if rows else ()) if _telling(name)]
        # A few moments are enough to see where it goes.
        for index in sorted({round((len(rows) - 1) * i / 5) for i in range(6)} if rows else ()):
            row = rows[index]
            parts = [f"{n} {row.values[n]:.3g}" for n in names if n in row.values]
            lines.append(f"  step {row.step:,}: {', '.join(parts)}")
        return "\n".join(lines)

    def _try(
        self,
        world: str,
        vary: Mapping[str, Sequence[Any]],
        seeds: int,
        changes: Mapping[str, Any],
    ) -> str:
        started = self._jobs.experiment(self._known(world), vary, seeds, changes)
        count = len(experiment.variants(vary)) * seeds
        return f"{started} is training {count} Runs, one after another"


def _one(name: str) -> str:
    """A name that becomes an argument of a command, and must not be taken for an option."""
    if not name or name.startswith("-"):
        raise ValueError(f"{name!r} is not the name of a Run or an experiment")
    return name


def _telling(metric: str) -> bool:
    return metric.endswith(("/return", "/length", "_random", "entropy", "failed_worlds")) or (
        "score_against" in metric or metric == "steps_per_second"
    )


def _set(changes: Mapping[str, Any]) -> list[str]:
    return [f"--set={name}={json.dumps(value)}" for name, value in changes.items()]


def _complete(tool: Tool, given: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments with every default, or an explanation of what is wrong with them."""
    if unknown := set(given) - set(tool.takes):
        raise ValueError(f"{tool.name} does not take {', '.join(sorted(unknown))}")
    complete: dict[str, Any] = {}
    for name, about in tool.takes.items():
        if name not in given and "default" not in about:
            raise ValueError(f"{tool.name} needs {name}: {about['description']}")
        value = given.get(name, about.get("default"))
        kinds = _KINDS[cast("str", about["type"])]
        if not isinstance(value, kinds) or isinstance(value, bool):
            raise ValueError(f"{name} must be of the type {about['type']}")
        complete[name] = value
    return complete
