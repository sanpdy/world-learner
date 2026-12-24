"""Finding an environment by the name a configuration gives it."""

import importlib
from collections.abc import Callable, Mapping
from typing import Any

from .dense import DenseEnv

type MakeDense = Callable[..., DenseEnv]

_marked: set[MakeDense] = set()


def environment[F: MakeDense](make: F) -> F:
    """Allow a function to be named in a configuration, as `package.module:function`.

    It is called with the number of worlds, then the settings as keyword arguments. Without this
    mark a configuration that came from somebody else could call any function on the computer.
    """
    _marked.add(make)
    return make


def make(name: str, worlds: int, settings: Mapping[str, Any]) -> DenseEnv:
    module, _, function = name.partition(":")
    if not module or not function:
        raise LookupError(f"{name!r} is not a name like package.module:function")
    try:
        found = getattr(importlib.import_module(module), function, None)
    except ModuleNotFoundError as error:
        raise LookupError(f"cannot find {name}: {error}") from error
    if found is None or found not in _marked:
        raise LookupError(f"{name} is not marked with @environment")
    return found(worlds, **settings)
