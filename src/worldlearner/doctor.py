"""Report what this machine can do, so problems show up before a Run starts."""

import importlib
import importlib.metadata
import platform
from collections.abc import Iterator

PACKAGES = ("numpy", "torch", "torchrl", "warp-lang", "mujoco", "mujoco-warp")


def host_kind() -> str:
    """Name the side of the computer this process runs on."""
    if platform.system() == "Linux" and "microsoft" in platform.release().lower():
        return "WSL2"
    return platform.system()


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _gpu() -> str:
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return "unknown: PyTorch is not installed (uv sync --all-extras)"
    if not torch.cuda.is_available():
        return "none visible to PyTorch"
    properties = torch.cuda.get_device_properties(0)
    return f"{properties.name}, {properties.total_memory / 2**30:.0f} GiB"


def report() -> Iterator[tuple[str, str]]:
    """Yield label and value pairs, in display order."""
    yield "host", host_kind()
    yield "python", platform.python_version()
    yield "gpu", _gpu()
    for package in PACKAGES:
        yield package, _version(package)
