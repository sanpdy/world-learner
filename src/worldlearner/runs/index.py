"""A list of Runs that opens quickly.

The folders are the record and `index.sqlite` is only a copy of parts of them. Each listing first
looks for folders that changed, so deleting the file loses nothing but a little time.
"""

import contextlib
import sqlite3
from pathlib import Path
from typing import NamedTuple

from .files import PARTIAL
from .record import Damaged, Run, Status

VERSION = 2  # raise it when the table changes: an old index is then rebuilt


class Entry(NamedTuple):
    id: str
    name: str
    created: str
    status: str
    step: int
    parent: str | None
    world: str
    """The name of its environment."""


def entries(root: Path) -> list[Entry]:
    """List the Runs in `root`, newest first."""
    if not root.is_dir():
        return []
    path = root / "index.sqlite"
    try:
        return _entries(root, path)
    except sqlite3.DatabaseError:
        path.unlink(missing_ok=True)
        return _entries(root, path)


def _entries(root: Path, path: Path) -> list[Entry]:
    with contextlib.closing(sqlite3.connect(path, timeout=10)) as database, database:
        database.execute("BEGIN IMMEDIATE")
        if database.execute("PRAGMA user_version").fetchone()[0] != VERSION:
            database.execute("DROP TABLE IF EXISTS runs")
            database.execute(
                "CREATE TABLE runs (id TEXT PRIMARY KEY, name TEXT, created TEXT, ending TEXT, "
                "step INTEGER, parent TEXT, world TEXT, stamp TEXT)"
            )
            database.execute(f"PRAGMA user_version = {VERSION}")
        known = dict(database.execute("SELECT id, stamp FROM runs"))
        present = {
            folder.name: _stamp(folder)
            for folder in root.iterdir()
            if folder.is_dir()
            and not folder.name.startswith(PARTIAL)
            and (folder / "run.json").exists()
        }
        for gone in known.keys() - present.keys():
            database.execute("DELETE FROM runs WHERE id = ?", (gone,))
        for run_id, stamp in present.items():
            if known.get(run_id) != stamp:
                database.execute(
                    "INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (*_read(root / run_id), stamp),
                )
        rows = database.execute(
            "SELECT id, name, created, ending, step, parent, world FROM runs "
            "ORDER BY created DESC, id"
        ).fetchall()
    return [
        # Whether an unfinished Run is alive can change without any file changing.
        Entry(i, name, created, ending or Run(root / i).status(), step, parent, world)
        for i, name, created, ending, step, parent, world in rows
    ]


def _stamp(folder: Path) -> str:
    """Changes whenever something in the index would."""
    parts: list[str] = []
    for name in ("run.json", "events.jsonl", "checkpoints"):
        with contextlib.suppress(FileNotFoundError):
            stat = (folder / name).stat()
            parts.append(f"{stat.st_mtime_ns}:{stat.st_size}")
    return " ".join(parts)


def _read(folder: Path) -> tuple[str, str, str, Status | str | None, int, str | None, str]:
    try:
        run = Run(folder)
        saved = run.checkpoints()
        step = max([event["step"] for event in run.events()] + [c.step for c in saved], default=0)
        parent = f"{run.parent.run}@{run.parent.step}" if run.parent else None
        world = str(run.config.get("environment", {}).get("name", ""))
        return run.id, run.name, run.created, run.ending(), step, parent, world
    except (Damaged, OSError, ValueError, KeyError, TypeError):
        return folder.name, folder.name, "", "damaged", 0, None, ""
