"""Each module may import only the modules listed for it here."""

import ast
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1] / "src" / "worldlearner"

ALLOWED: dict[str, set[str]] = {
    "core": set(),
    "scene": {"core"},
    "kit": {"core", "scene"},
    "worlds": {"core", "scene", "kit"},
    "adapters": {"core", "scene"},
    "learn": {"core"},
    "runs": {"core", "scene", "learn"},
    "server": {"runs", "scene", "kit"},
    "assist": {"runs", "kit"},
}
# These sit above the modules and may use any of them.
TOP_LEVEL = {"__init__", "cli", "__main__", "doctor"}


def imported_modules(source: str, package: str, depth: int = 1) -> set[str]:
    """Return the first-party modules that `source` imports.

    `depth` is how many packages deep the file sits below `worldlearner`.
    """
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            elif node.level <= depth:
                continue  # relative, and still inside the same module
            else:
                base = ".".join(["worldlearner", *([node.module] if node.module else [])])
            names = [f"{base}.{alias.name}" for alias in node.names]
        for name in names:
            parts = name.split(".")
            if parts[0] == "worldlearner" and len(parts) > 1:
                found.add(parts[1])
    return found - {package}


def violations(package: str, source: str, depth: int = 1) -> set[str]:
    return imported_modules(source, package, depth) - ALLOWED[package]


def source_files() -> list[Path]:
    return [p for p in ROOT.rglob("*.py") if p.relative_to(ROOT).parts[0] in ALLOWED]


def test_every_module_is_in_the_table() -> None:
    present = {p.stem if p.is_file() else p.name for p in ROOT.iterdir() if p.name != "__pycache__"}
    assert present - {"py"} <= set(ALLOWED) | TOP_LEVEL


@pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT.parents[1] / ".git").exists(), reason="not a clone"
)
def test_no_source_is_ignored() -> None:
    """An ignored module is also missing from the linter's work and from the built package."""
    command = ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "--", "*.py"]
    ignored = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert not ignored


def test_modules_import_only_what_is_allowed() -> None:
    for path in source_files():
        inside = path.relative_to(ROOT).parts
        bad = violations(inside[0], path.read_text(encoding="utf-8"), len(inside) - 1)
        assert not bad, f"{path.relative_to(ROOT)} may not import {sorted(bad)}"


@pytest.mark.parametrize(
    "source",
    [
        "import worldlearner.worlds.duel",
        "from worldlearner.worlds import duel",
        "from worldlearner import worlds",
        "from ..worlds import duel",
        "from .. import worlds",
        "def late():\n    from worldlearner.worlds.duel import Duel",
    ],
)
def test_learn_importing_worlds_is_caught(source: str) -> None:
    assert violations("learn", source) == {"worlds"}


def test_allowed_and_internal_imports_pass() -> None:
    source = (
        "import torch\nfrom worldlearner.core import spec\nfrom . import ppo\nfrom .ppo import x"
    )
    assert not violations("learn", source)
