"""What a Run was made with: source, packages and machine."""

import importlib.metadata
import os
import platform
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

LARGEST_NEW_FILE = 2_000_000
"""New files above this many bytes are named but not kept."""


def collect(source: Path) -> tuple[dict[str, Any], bytes]:
    """Describe the present, and return a patch with the changes that are not committed.

    The patch includes new files, because a world under development often has no commit yet. It
    leaves out ignored files. Whoever receives a copy of the Run can read it.
    """
    code, patch = _source(source)
    installed = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}
    return {
        "source": code,
        "system": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "gpus": _gpus(),
        "packages": dict(sorted(installed.items(), key=lambda item: item[0].lower())),
    }, patch


def _run(*command: str, env: Mapping[str, str] | None = None, stdin: bytes = b"") -> bytes | None:
    try:
        return subprocess.run(
            command, env=env, input=stdin, capture_output=True, check=True, timeout=60
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _gpus() -> list[dict[str, str]]:
    listed = _run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader")
    rows = [line.split(", ") for line in (listed or b"").decode().splitlines()]
    return [{"name": row[0], "driver": row[-1]} for row in rows]


def _source(folder: Path) -> tuple[dict[str, Any] | None, bytes]:
    # Another repository may be named by the environment, for example inside a Git hook.
    clean = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    found = _run("git", "-C", str(folder), "rev-parse", "--show-toplevel", env=clean)
    if found is None:
        return None, b""
    top = Path(found.decode().strip())

    def git(*args: str, stdin: bytes = b"", env: Mapping[str, str] = clean) -> bytes | None:
        return _run("git", "-C", str(top), *args, env=env, stdin=stdin)

    head = git("rev-parse", "--verify", "HEAD")
    if head is None:
        return {"repository": top.name, "commit": None, "changes": "unknown"}, b""
    new = (git("ls-files", "--others", "--exclude-standard", "-z") or b"").split(b"\0")
    keep: list[bytes] = []
    left_out: list[str] = []
    for name in filter(None, new):
        path = top / os.fsdecode(name)
        if path.is_file() and path.stat().st_size <= LARGEST_NEW_FILE:
            keep.append(name)
        else:
            left_out.append(name.decode(errors="replace"))

    # Git compares through an index. Use a private one, so that the user's is not touched.
    with tempfile.TemporaryDirectory() as scratch:
        real_index, real_objects = (
            top / (git("rev-parse", "--git-path", name) or b"").decode().strip()
            for name in ("index", "objects")
        )
        if real_index.is_file():
            shutil.copyfile(real_index, Path(scratch) / "index")
        env = clean | {
            "GIT_INDEX_FILE": str(Path(scratch) / "index"),
            "GIT_OBJECT_DIRECTORY": scratch,
            "GIT_ALTERNATE_OBJECT_DIRECTORIES": str(real_objects),
            "GIT_LITERAL_PATHSPECS": "1",
        }
        patch = None
        if git("add", "--update", env=env) is not None and (
            not keep
            or git(
                "add",
                "--pathspec-from-file=-",
                "--pathspec-file-nul",
                env=env,
                stdin=b"\0".join(keep),
            )
            is not None
        ):
            patch = git(
                "diff", "--cached", "--binary", "--no-ext-diff", "--no-textconv", "HEAD", env=env
            )
    state: dict[str, Any] = {"repository": top.name, "commit": head.decode().strip()}
    state["changes"] = "unknown" if patch is None else "kept" if patch or left_out else "none"
    if left_out:
        state["left_out"] = left_out
    return state, patch or b""
