"""Finding an environment by the name a configuration gives it.

A name is either `package.module:function`, for an installed one marked with `@environment`, or the
name of a world folder. That is a folder with a `world.py` whose `make` builds the environment.
"""

import importlib
import inspect
import re
import sys
import traceback
from collections.abc import Callable, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from .config import BadConfig
from .dense import DenseEnv

type MakeDense = Callable[..., DenseEnv]

CODE = "world.py"
WORLD_NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")
_PACKAGE = "worldlearner_worlds"  # so that a world called "random" does not hide Python's own
_marked: set[MakeDense] = set()


def environment[F: MakeDense](make: F) -> F:
    """Allow a function to be named in a configuration, as `package.module:function`.

    It is called with the number of worlds, then the settings as keyword arguments. Without this
    mark a configuration that came from somebody else could call any function on the computer.
    """
    _marked.add(make)
    return make


def find(name: str, within: Path | None = None) -> MakeDense:
    """The function behind a name. World folders are looked for in `within`, by default here."""
    module, colon, function = name.partition(":")
    if not colon:
        return _from_folder(name, within or Path.cwd())
    try:
        found = getattr(importlib.import_module(module), function, None)
    except ModuleNotFoundError as error:
        raise LookupError(f"cannot find {name}: {error}") from error
    if found is None or found not in _marked:
        raise LookupError(f"{name} is not marked with @environment")
    return found


def make(
    name: str, worlds: int, settings: Mapping[str, Any], within: Path | None = None
) -> DenseEnv:
    return find(name, within)(worlds, **settings)


def complete(make: MakeDense, given: Mapping[str, Any]) -> dict[str, Any]:
    """Add the defaults of `make` to the settings, and refuse those that do not fit."""
    known = list(inspect.signature(make).parameters.values())[1:]  # the first is how many worlds
    names = [p.name for p in known if p.kind is not p.VAR_KEYWORD]
    if len(names) == len(known) and (extra := set(given) - set(names)):
        raise BadConfig(f"no setting {', '.join(sorted(extra))}, only {', '.join(names) or 'none'}")
    settings = dict(given)
    for one in known:
        if one.kind is one.VAR_KEYWORD:
            continue
        if one.default is one.empty:
            if one.name not in given:
                raise BadConfig(f"the setting {one.name} is missing")
            continue
        value = settings.setdefault(one.name, one.default)
        kind = cast("type[object]", type(one.default))
        fits = type(value) is kind or (kind is float and type(value) is int)
        if one.default is not None and not fits:
            raise BadConfig(f"{one.name} must be {kind.__name__}, not {value!r}")
    return settings


def _from_folder(name: str, within: Path) -> MakeDense:
    folder = within.absolute() / name
    if not WORLD_NAME.fullmatch(name) or not (folder / CODE).is_file():
        raise LookupError(f"there is no world {name} in {within}")
    package = f"{_PACKAGE}.{name}"
    before = sys.modules.get(package)
    if before is None or list(before.__path__) != [str(folder)]:
        forget(name)
        for title, places in ((_PACKAGE, list[str]()), (package, [str(folder)])):
            module = ModuleType(title)
            module.__path__ = places
            sys.modules[title] = module
    found = getattr(importlib.import_module(f"{package}.world"), "make", None)
    if not callable(found):
        raise LookupError(f"{name}/{CODE} has no function make(worlds, ...)")
    return cast("MakeDense", found)


def forget(name: str) -> None:
    """Read the code of a world folder again the next time it is needed."""
    package = f"{_PACKAGE}.{name}"
    for loaded in [m for m in sys.modules if m == package or m.startswith(package + ".")]:
        del sys.modules[loaded]
    importlib.invalidate_caches()


def blame(error: BaseException) -> str:
    """The line in a world folder that an error comes from, or "" if it is not from one."""
    if isinstance(error, SyntaxError) and error.filename:
        return f"{Path(error.filename).name}, line {error.lineno}"
    found = ""
    for frame, line in traceback.walk_tb(error.__traceback__):
        if str(frame.f_globals.get("__name__", "")).startswith(_PACKAGE + "."):
            code = frame.f_code
            found = f"{Path(code.co_filename).name}, line {line}, in {code.co_name}"
    return found
