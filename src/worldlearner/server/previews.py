"""The process that plays a world again whenever its code changes."""

import contextlib
import json
import shutil
import subprocess
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from worldlearner.runs import files

STATE = "preview.json"


class Previews:
    """Keeps at most one process, for the world that was asked for last.

    It ends by itself when this server does, because its input is closed then.
    """

    def __init__(self, root: Path, within: Path) -> None:
        self._root, self._within = root.absolute(), within
        self._out = self._root / ".studio" / "preview"
        self._world, self._asked = "", ""
        self._process: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()

    def ask(self, world: str, settings: Mapping[str, Any]) -> dict[str, Any]:
        """How the world plays with these settings, or the state before while that is prepared."""
        with self._lock:
            if self._world != world or self._process is None or self._process.poll() is not None:
                self._start(world)
            asked = json.dumps(settings)
            if asked != self._asked and self._process and self._process.stdin:
                self._process.stdin.write(asked + "\n")
                self._process.stdin.flush()
                self._asked = asked
        state = self._out / STATE
        return files.read_json(state) if state.exists() else {"number": 0, "problems": []}

    def replay(self, world: str, name: str) -> Path:
        path = self._out / name
        if world != self._world or path not in self._out.glob("*.wlreplay"):
            raise LookupError(f"there is no replay {name}")
        return path

    def close(self) -> None:
        if self._process and self._process.stdin:
            with contextlib.suppress(OSError):  # it may be gone already
                self._process.stdin.close()
            self._process.wait(timeout=20)

    def _start(self, world: str) -> None:
        self.close()
        shutil.rmtree(self._out, ignore_errors=True)
        self._out.mkdir(parents=True)
        command = ["preview", world, f"--root={self._root}", f"--out={self._out}"]
        with (self._out / "log").open("wb") as log:
            self._process = subprocess.Popen(
                [sys.executable, "-m", "worldlearner", *command],
                cwd=self._within,
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
        self._world, self._asked = world, "{}"
