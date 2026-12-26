"""The folder that records a Run, and the writer that adds to it.

    <run id>/
      run.json          identity, seed and parent; never changes
      config.json       the complete settings; never changes
      provenance.json   source, packages and machine; never changes
      world.json        who acts, what they see and what is rewarded
      source/           the folder of the world, as it was when the Run was made, if it has one
      stop              there while somebody wants the Run to stop
      changes.patch     source changes that were not committed, if there were any
      events.jsonl      when each attempt started and how it ended
      metrics/0001.jsonl    one file per attempt
      checkpoints/000000004096/
      replays/          recorded episodes, made by evaluations
      evaluations/      one file each; kept apart from what training reports
      ratings.json      how strong the Checkpoints are, in games of one against one

A Run is started once and may be continued after an interruption, which is a new attempt. Its
settings never change: a different task is a new Run whose parent is a Checkpoint of this one.
"""

import math
import re
import secrets
import shutil
import traceback
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, NamedTuple, Self

from . import checkpoints, files
from .checkpoints import Checkpoint, Damaged
from .provenance import collect

if TYPE_CHECKING:
    from torch import Tensor

FORMAT = 1
RATINGS = "ratings.json"


class Status(StrEnum):
    RUNNING = "running"
    FINISHED = "finished"
    STOPPED = "stopped"
    """Somebody ended it early. It can be continued."""
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    """The process died without a word, for example in a power cut."""


class Unavailable(Exception):
    """This Run cannot be continued: it is finished, or running already."""


class Parent(NamedTuple):
    run: str
    step: int
    digest: str


class Metric(NamedTuple):
    step: int
    time: str
    values: dict[str, float]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Run:
    """Reads one Run. Nothing here changes it, so it is safe while the Run is being written."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        try:
            about = files.read_json(folder / "run.json")
            if about["format"] != FORMAT:
                raise Damaged(f"{folder.name} uses format {about['format']}, not {FORMAT}")
            self.id: str = about["id"]
            self.name: str = about["name"]
            self.created: str = about["created"]
            self.seed: int = about["seed"]
            self.parent = Parent(**about["parent"]) if about["parent"] else None
            if self.id != folder.name:
                raise Damaged(f"the folder {folder.name} holds the Run {self.id}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise Damaged(f"{folder.name} is not a readable Run: {error}") from error

    @property
    def config(self) -> dict[str, Any]:
        return files.read_json(self.folder / "config.json")

    @property
    def provenance(self) -> dict[str, Any]:
        return files.read_json(self.folder / "provenance.json")

    @property
    def world(self) -> dict[str, Any] | None:
        """What the environment said about itself, once the Run has started."""
        path = self.folder / "world.json"
        return files.read_json(path) if path.exists() else None

    @property
    def code(self) -> Path | None:
        """The folder with the copied folder of the world. Without one, the world is installed."""
        path = self.folder / "source"
        return path if path.is_dir() else None

    def events(self) -> list[dict[str, Any]]:
        return list(files.read_log(self.folder / "events.jsonl"))

    def ending(self) -> Status | None:
        """How the last attempt ended, or None if it has not said."""
        events = self.events()
        if not events or events[-1]["kind"] == "started":
            return None
        return Status(events[-1]["kind"])

    def status(self) -> Status:
        # Look at the lock before and after, or a Run that ends or starts in between looks dead.
        lock = files.Lock(self.folder / "lock")
        held = lock.held()
        return self.ending() or (Status.RUNNING if held or lock.held() else Status.INTERRUPTED)

    def metrics(self) -> list[Metric]:
        """Training metrics as one history.

        An attempt continues from a Checkpoint, so anything the attempts before it recorded after
        that step was undone and is left out.
        """
        kept: list[Metric] = []
        for event in self.events():
            if event["kind"] != "started":
                continue
            kept = [row for row in kept if row.step <= event["step"]]
            for row in files.read_log(self.folder / "metrics" / f"{event['attempt']:04d}.jsonl"):
                values = {name: float(value) for name, value in row["values"].items()}
                kept.append(Metric(row["step"], row["time"], values))
        return kept

    def checkpoints(self) -> list[Checkpoint]:
        """Every finished Checkpoint, oldest first. Their contents are checked when loaded."""
        folder = self.folder / "checkpoints"
        return [Checkpoint(p) for p in sorted(folder.iterdir()) if re.fullmatch(r"\d{12}", p.name)]

    def latest(self) -> Checkpoint | None:
        """The newest Checkpoint whose files are all intact."""
        return next((c for c in reversed(self.checkpoints()) if c.intact()), None)

    def as_parent(self, checkpoint: Checkpoint) -> Parent:
        checkpoint.verify()
        return Parent(self.id, checkpoint.step, checkpoint.digest)

    def replays(self) -> list[Path]:
        """Recorded episodes, by the step of their Checkpoint."""
        return sorted((self.folder / "replays").glob("[!.]*.wlreplay"))

    def evaluations(self) -> list[dict[str, Any]]:
        """Every evaluation, oldest first."""
        return [files.read_json(p) for p in sorted((self.folder / "evaluations").glob("[!.]*"))]

    def add_evaluation(self, checkpoint: Checkpoint, results: Mapping[str, Any]) -> dict[str, Any]:
        """Keep a measurement of one Checkpoint. Allowed at any time, also after the end."""
        about = {"time": _now(), "step": checkpoint.step, "digest": checkpoint.digest}
        name = f"{datetime.now(UTC):%Y%m%d-%H%M%S-%f}-{secrets.token_hex(3)}.json"
        files.write_json(self.folder / "evaluations" / name, about | dict(results))
        return about | dict(results)

    def ratings(self) -> dict[str, Any] | None:
        """The newest ratings, if there are any."""
        path = self.folder / RATINGS
        return files.read_json(path) if path.exists() else None

    def add_ratings(self, results: Mapping[str, Any]) -> dict[str, Any]:
        """Keep how strong the Checkpoints are, instead of what was found out before."""
        about = {"time": _now(), **results}
        files.write_json(self.folder / RATINGS, about)
        return about

    def ask_to_stop(self) -> None:
        """Ask the process that trains this Run to save and stop after its present update."""
        if self.status() is not Status.RUNNING:
            raise Unavailable(f"{self.id} is not running")
        (self.folder / "stop").touch()

    def resume(self) -> "Writer":
        """Begin another attempt, from `Writer.start` or from nothing if there is no Checkpoint."""
        return Writer(self)

    def copy(self, root: Path) -> "Run":
        """Copy this Run into another folder of Runs, on this computer or for another one."""
        final = root / self.id
        if final.exists():
            raise FileExistsError(f"{root} already has the Run {self.id}")
        root.mkdir(parents=True, exist_ok=True)
        partial = root / f"{files.PARTIAL}{self.id}-{secrets.token_hex(4)}"
        try:
            shutil.copytree(
                self.folder,
                partial,
                ignore=shutil.ignore_patterns("lock", "stop", files.PARTIAL + "*"),
            )
            for source in self.checkpoints():
                copied = Checkpoint(partial / "checkpoints" / source.folder.name)
                # A Checkpoint that is damaged here stays damaged there. That is not a bad copy.
                if copied.folder.exists() and not copied.intact() and source.intact():
                    raise Damaged(f"Checkpoint {source.step} was not copied correctly")
            for path in partial.rglob("*"):
                files.sync_folder(path) if path.is_dir() else files.sync(path)
            files.commit(partial, final)
        except BaseException:
            shutil.rmtree(partial, ignore_errors=True)
            raise
        return Run(final)


def create(
    root: Path,
    name: str,
    config: Mapping[str, Any],
    *,
    seed: int,
    source: Path,
    code: Path | None = None,
    start: tuple[Run, Checkpoint] | None = None,
) -> Run:
    """Record a new Run. `source` is any path inside the code that defines its world.

    `code` is the folder of a world to copy into the Run. So the Run can be continued and measured
    under the rules it learned, however the world is changed later. This also means that working
    with a Run that somebody else made runs their code.

    With `start` it is a Fork: its first Checkpoint is a copy of the policy in that one, so it never
    needs its parent again. The optimizer is not copied, because it was tuned to another task.
    """
    parent = start[0].as_parent(start[1]) if start else None
    created = datetime.now(UTC)
    plain = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "run"
    run_id = f"{created:%Y%m%d-%H%M%S}-{plain}-{secrets.token_hex(3)}"
    provenance, patch = collect(source)
    contents = {
        "run.json": {
            "format": FORMAT,
            "id": run_id,
            "name": name,
            "created": created.isoformat(timespec="milliseconds"),
            "seed": seed,
            "parent": parent._asdict() if parent else None,
        },
        "config.json": dict(config),
        "provenance.json": provenance,
    }
    texts = {file: files.to_json(value).encode() for file, value in contents.items()}
    if patch:
        texts["changes.patch"] = patch
    root.mkdir(parents=True, exist_ok=True)
    partial = root / (files.PARTIAL + run_id)
    for folder in ("metrics", "checkpoints", "evaluations", "replays"):
        (partial / folder).mkdir(parents=True)
    for file, text in texts.items():
        (partial / file).write_bytes(text)
        files.sync(partial / file)
    if code:
        ignored = shutil.ignore_patterns("__pycache__", ".*", "runs", "*.glb")
        shutil.copytree(code, partial / "source" / code.name, ignore=ignored)
        for path in (partial / "source").rglob("*"):
            files.sync_folder(path) if path.is_dir() else files.sync(path)
    if start:
        policy = start[1].load().policy
        checkpoints.save(partial / "checkpoints", 0, policy, {}, {"step": 0})
    files.commit(partial, root / run_id)
    return Run(root / run_id)


class Writer:
    """One attempt at a Run. Only one can exist at a time, and leaving its `with` block ends it."""

    def __init__(self, run: Run) -> None:
        self.run, self._ended = run, False
        self._lock = files.Lock(run.folder / "lock")
        if not self._lock.acquire():
            raise Unavailable(f"{run.id} is already running")
        try:
            if run.ending() is Status.FINISHED:
                raise Unavailable(f"{run.id} is finished. Start a new Run from its Checkpoint")
            (run.folder / "stop").unlink(missing_ok=True)
            for left_over in (run.folder / "checkpoints").glob(files.PARTIAL + "*"):
                shutil.rmtree(left_over)
            self.start = run.latest()
            """The Checkpoint to continue from."""
            self._events = files.open_log(run.folder / "events.jsonl")
            self.attempt = 1 + sum(event["kind"] == "started" for event in run.events())
            self._metrics = files.open_log(run.folder / "metrics" / f"{self.attempt:04d}.jsonl")
            self._last_step = self.start.step if self.start else 0
            self._event("started")
        except BaseException:
            self._lock.release()
            raise

    def asked_to_stop(self) -> bool:
        return (self.run.folder / "stop").exists()

    def _event(self, kind: str, **more: Any) -> None:
        row = {"kind": kind, "time": _now(), "attempt": self.attempt, "step": self._last_step}
        files.append(self._events, row | more, durable=True)

    def world(self, about: Mapping[str, Any]) -> None:
        files.write_json(self.run.folder / "world.json", dict(about))

    def metrics(self, step: int, values: Mapping[str, float]) -> None:
        # JSON has no NaN or infinity, and a diverging loss is worth seeing, so those are text.
        row = {k: float(v) if math.isfinite(v) else str(float(v)) for k, v in values.items()}
        files.append(self._metrics, {"step": step, "time": _now(), "values": row}, durable=False)
        self._last_step = max(self._last_step, step)

    def checkpoint(
        self,
        step: int,
        policy: "Mapping[str, Tensor]",
        resume: "Mapping[str, Tensor]",
        state: Mapping[str, Any],
    ) -> Checkpoint:
        saved = checkpoints.save(self.run.folder / "checkpoints", step, policy, resume, state)
        self._last_step = max(self._last_step, step)
        return saved

    def end(self, status: Status, error: BaseException | None = None) -> None:
        """Say how it ended and let go of the Run. Only the first call counts."""
        if self._ended:
            return
        self._ended = True
        details = {"error": "".join(traceback.format_exception(error))} if error else {}
        self._event(status, **details)
        (self.run.folder / "stop").unlink(missing_ok=True)
        self._events.close()
        self._metrics.close()
        self._lock.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, _: TracebackType | None
    ) -> None:
        if error is None:
            self.end(Status.FINISHED)
        elif isinstance(error, Exception):
            self.end(Status.FAILED, error)
        else:  # Ctrl+C, or the program was told to exit
            self.end(Status.STOPPED)
