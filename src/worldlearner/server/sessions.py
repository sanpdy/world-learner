"""The process in which a world goes on live, for one viewer at a time."""

import contextlib
import json
import secrets
import subprocess
import sys
import tempfile
import threading
from collections.abc import AsyncGenerator, Mapping
from pathlib import Path
from typing import IO, Any, cast

import anyio

from worldlearner.runs.jobs import Refused


class Sessions:
    """Keeps at most one. It ends when its viewer stops reading, or when another one starts."""

    def __init__(self, root: Path, within: Path) -> None:
        self._root, self._within = root.absolute(), within
        self._id = ""
        self._process: subprocess.Popen[bytes] | None = None
        self._log: IO[bytes] | None = None
        self._lock = threading.Lock()

    def start(self, world: str, by: str, settings: Mapping[str, Any], seed: int) -> str:
        command = [world, f"--root={self._root}", f"--by={by}", f"--seed={seed}"]
        command.append(f"--settings={json.dumps(settings)}")
        with self._lock:
            self._stop()
            self._log = tempfile.TemporaryFile()  # noqa: SIM115
            self._process = subprocess.Popen(
                [sys.executable, "-m", "worldlearner", "host", *command],
                cwd=self._within,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            self._id = secrets.token_hex(4)
            return self._id

    def tell(self, session: str, command: Mapping[str, Any]) -> None:
        with self._lock:
            process = self._here(session)
            assert process.stdin
            try:
                process.stdin.write(json.dumps(command).encode() + b"\n")
                process.stdin.flush()
            except OSError:
                raise Refused("the world has stopped") from None

    async def stream(self, session: str) -> AsyncGenerator[bytes]:
        """What the process writes, which is a replay that grows. An error is its last words."""
        process, log = self._here(session), self._log
        assert process.stdout and log
        # A pipe opened by Popen is buffered, and so it can also return what is there already.
        read = cast("Any", process.stdout).read1
        try:
            while part := await anyio.to_thread.run_sync(read, 1 << 16, abandon_on_cancel=True):
                yield part
            if process.wait(timeout=20):
                log.seek(0)
                said = log.read().decode(errors="replace").strip().splitlines()
                yield b"FAIL" + (said[-1] if said else "the world has stopped").encode()
        finally:
            with self._lock:
                if session == self._id:
                    self._stop()

    def _here(self, session: str) -> "subprocess.Popen[bytes]":
        if session != self._id or self._process is None:
            raise LookupError("this world has stopped")
        return self._process

    def _stop(self) -> None:
        """Its input ends, and so it does."""
        process, self._process = self._process, None
        if process and process.stdin:
            with contextlib.suppress(OSError):
                process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
