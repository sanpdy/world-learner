"""Starting `wl` commands that go on when the server stops."""

import json
import re
import secrets
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .experiment import FOLDER

NAME = re.compile(r"[A-Za-z_][\w-]*(\.[A-Za-z_][\w-]*)*")


class Refused(Exception):
    """The command ended with an error. The text is what it said."""


@dataclass(frozen=True)
class Job:
    id: str
    run: str
    command: str
    """As it could be typed."""
    process: "subprocess.Popen[bytes]"
    log: Path

    def describe(self) -> dict[str, Any]:
        code = self.process.poll()
        state = "running" if code is None else "failed" if code else "finished"
        said = _said(self.log) if state == "failed" else ""
        return {
            "id": self.id,
            "run": self.run,
            "command": self.command,
            "state": state,
            "said": said,
        }


class Jobs:
    """The commands that this server started. They write to files, because a process whose output
    nobody reads any more would otherwise fail when the server stops."""

    def __init__(self, root: Path, within: Path) -> None:
        self._within = within
        self._root, self._logs = root.absolute(), root.absolute() / ".studio"
        self._jobs: list[Job] = []

    def train(self, preset: str, changes: Mapping[str, Any], name: str | None, seed: int) -> str:
        return self._start_run(["train", preset], changes, name, seed)

    def fork(
        self, run: str, step: int, changes: Mapping[str, Any], name: str | None, seed: int
    ) -> str:
        return self._start_run(["fork", run, f"--checkpoint={step}"], changes, name, seed)

    def experiment(
        self,
        world: str,
        vary: Mapping[str, Sequence[Any]],
        seeds: int,
        changes: Mapping[str, Any],
        name: str = "",
    ) -> str:
        """Start an experiment, and return its id."""
        command = ["try", world, f"--seeds={seeds}"]
        for setting, values in vary.items():
            command.append(f"--vary={_checked(setting)}={json.dumps(list(values))[1:-1]}")
        return self._start_run(command, changes, name, None, f"{FOLDER}/{{}}.json")

    def resume(self, run: str) -> str:
        return self._start_run(["resume", run], {}, None, None)

    def rate(self, run: str, games: int, others: Sequence[str]) -> Job:
        return self._start(["rate", run, f"--games={games}", *(f"--with={o}" for o in others)], run)

    def evaluate(
        self, run: str, step: int, episodes: int, seed: int, record: int, against: str
    ) -> Job:
        options = [f"--checkpoint={step}", f"--episodes={episodes}", f"--seed={seed}"]
        return self._start(
            ["evaluate", run, *options, f"--record={record}", f"--against={against}"], run
        )

    def list(self) -> list[dict[str, Any]]:
        return [job.describe() for job in self._jobs]

    def _start_run(
        self,
        command: Sequence[str],
        changes: Mapping[str, Any],
        name: str | None,
        seed: int | None,
        record: str = "{}/run.json",
    ) -> str:
        """Start training, and return the id of the Run once it is recorded in the file `record`."""
        options = [f"--set={_checked(key)}={json.dumps(value)}" for key, value in changes.items()]
        if name:
            options.append(f"--name={name}")
        if seed is not None:
            options.append(f"--seed={seed}")
        job = self._start([*command, *options], "")
        deadline = time.monotonic() + 120  # loading PyTorch for the first time can be slow
        while time.monotonic() < deadline:
            ended = job.process.poll()
            first, newline, _ = job.log.read_text("utf-8", "replace").partition("\n")
            if newline and (self._root / record.format(first.strip())).exists():
                run = first.strip()
                self._jobs[self._jobs.index(job)] = Job(
                    job.id, run, job.command, job.process, job.log
                )
                return run
            if ended is not None:
                self._jobs.remove(job)
                raise Refused(_said(job.log))
            time.sleep(0.05)
        job.process.kill()
        raise Refused("the Run did not start within two minutes")

    def _start(self, command: Sequence[str], run: str) -> Job:
        self._logs.mkdir(parents=True, exist_ok=True)
        job_id = secrets.token_hex(6)
        log = self._logs / f"{job_id}.log"
        # Its own group and no console, so that closing the Studio does not reach it.
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        with log.open("wb") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "worldlearner", *command, f"--root={self._root}"],
                cwd=self._within,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                creationflags=flags,
            )
        job = Job(job_id, run, subprocess.list2cmdline(["wl", *command]), process, log)
        self._jobs.append(job)
        return job


def _checked(name: str) -> str:
    if not NAME.fullmatch(name):
        raise Refused(f"{name!r} is not the name of a setting")
    return name


def _said(log: Path) -> str:
    """The last thing a command printed, without the prefix that is for terminals."""
    lines = log.read_text("utf-8", "replace").strip().splitlines()
    return lines[-1].removeprefix("wl: ") if lines else "the command ended without a word"
