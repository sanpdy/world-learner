"""Writing files so that they are either complete or absent, whenever the process dies."""

import contextlib
import hashlib
import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

PARTIAL = ".partial-"
"""Starts the name of anything not finished. Readers ignore it and the next writer removes it."""


def sync(path: Path) -> None:
    """Return once the file's contents are on the disk."""
    with path.open("r+b") as file:
        os.fsync(file.fileno())


def sync_folder(path: Path) -> None:
    """Return once the names in a folder are on the disk. Windows has no equivalent."""
    if sys.platform != "win32":
        handle = os.open(path, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)


def commit(partial: Path, final: Path) -> None:
    """Give a finished file or folder its real name. This is the moment it starts to exist."""
    if partial.is_dir():
        sync_folder(partial)
    for wait in (0.01, 0.05, 0.2, 0.5, 1.0, None):
        try:
            partial.replace(final)
            break
        except PermissionError:
            # On Windows a virus scanner or indexer may briefly hold a file that was just written.
            if sys.platform != "win32" or wait is None:
                raise
            time.sleep(wait)
    sync_folder(final.parent)


def to_json(value: object) -> str:
    """Standard JSON only: NaN and infinity are errors, because other readers reject them."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def write_json(path: Path, value: object) -> None:
    partial = path.with_name(PARTIAL + path.name)
    partial.write_text(to_json(value), encoding="utf-8")
    sync(partial)
    commit(partial, path)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} does not hold a JSON object")
    return value  # pyright: ignore[reportUnknownVariableType]


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def open_log(path: Path) -> IO[bytes]:
    """Open a file of JSON lines for appending, after removing a line that was cut short."""
    file = path.open("a+b")
    file.seek(0)
    contents = file.read()
    file.truncate(contents.rfind(b"\n") + 1)
    return file


def append(log: IO[bytes], row: dict[str, Any], *, durable: bool) -> None:
    """Add a row. It survives the process dying; `durable` rows also survive losing power."""
    log.write(json.dumps(row, ensure_ascii=False, allow_nan=False).encode() + b"\n")
    log.flush()
    if durable:
        os.fsync(log.fileno())


def read_log(path: Path) -> Iterator[dict[str, Any]]:
    """Read the complete rows. The last line may still be being written."""
    if path.exists():
        with path.open("rb") as file:
            for line in file:
                if line.endswith(b"\n"):
                    yield json.loads(line)


class Lock:
    """A lock on a file that the operating system releases when its holder dies."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file: IO[bytes] | None = None

    def acquire(self, patience: float = 1.0) -> bool:
        """Take the lock. The patience covers a reader that is checking `held` right now."""
        give_up = time.monotonic() + patience
        while not self._try():
            if time.monotonic() >= give_up:
                return False
            time.sleep(0.02)
        return True

    def release(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def held(self) -> bool:
        """Whether somebody has the lock now."""
        if self._file is not None:
            return True
        if not self.path.exists():
            return False
        with contextlib.suppress(PermissionError):  # read-only: nobody can be writing here
            if not self._try():
                return True
            self.release()
        return False

    def _try(self) -> bool:
        file = self.path.open("a+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            file.close()
            return False
        self._file = file
        return True
