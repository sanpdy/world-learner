"""Complete small worlds to start from. Each folder is copied as it is."""

import shutil
from pathlib import Path

TEMPLATES = {
    "tick-2d": "A runner on ledges collects gems and avoids falling rocks",
}


def copy(template: str, folder: Path) -> None:
    """Make a new world folder from a template."""
    if template not in TEMPLATES:
        raise LookupError(f"there is no template {template}, only {', '.join(TEMPLATES)}")
    if folder.exists():
        raise FileExistsError(f"{folder} exists already")
    source = Path(__file__).parent / template.replace("-", "_")
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns("__pycache__"))
