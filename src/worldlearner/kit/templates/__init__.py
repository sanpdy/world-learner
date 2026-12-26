"""Complete small worlds to start from. Each folder is copied as it is."""

import shutil
from pathlib import Path

TEMPLATES = {
    "runner": "2D, one agent: a runner on ledges collects gems and avoids falling rocks",
    "walker": "3D with real physics: a robot learns to walk to flags",
    "sumo": "3D with real physics, one against one: robots push each other out of a ring",
    "duel": "2D, one against one: two fighters strike, guard, throw and learn from each other",
    "minichess": "Turn by turn, two players: chess on a small board, learned by playing itself",
    "crates": "A puzzle: push every crate onto a mark, in thousands of different levels",
    "village": "A society: farmers and woodcutters trade to survive, have children and grow old",
    "realm": "A living map in pixels: villages farm, build, claim land and go to war as kingdoms",
}


def guide() -> str:
    """How worlds are made, on one page."""
    return (Path(__file__).parents[1] / "guide.txt").read_text("utf-8")


def copy(template: str, folder: Path) -> None:
    """Make a new world folder from a template."""
    if template not in TEMPLATES:
        raise LookupError(f"there is no template {template}, only {', '.join(TEMPLATES)}")
    if folder.exists():
        raise FileExistsError(f"{folder} exists already")
    source = Path(__file__).parent / template.replace("-", "_")
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns("__pycache__"))
