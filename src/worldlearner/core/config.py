"""Turning plain JSON values into typed settings, and saying exactly what does not fit."""

import dataclasses
import types
import typing
from collections.abc import Mapping
from typing import Any


class BadConfig(ValueError):
    """A setting has the wrong name or type."""


def build[T](kind: type[T], values: object, where: str = "") -> T:
    """Make the dataclass `kind` from a JSON object. Missing settings keep their defaults."""
    if not isinstance(values, Mapping):
        raise BadConfig(f"{where or 'the configuration'} must be an object")
    given: Mapping[str, object] = values  # pyright: ignore[reportUnknownVariableType]
    hints = typing.get_type_hints(kind)
    fields = {field.name: field for field in dataclasses.fields(typing.cast("Any", kind))}
    prefix = f"{where}." if where else ""
    for name in given:
        if name not in fields:
            raise BadConfig(f"there is no setting {prefix}{name}. Here are: {', '.join(fields)}")
    for name, field in fields.items():
        required = field.default is field.default_factory is dataclasses.MISSING
        if required and name not in given:
            raise BadConfig(f"{prefix}{name} is missing")
    made = {name: _convert(hints[name], value, prefix + name) for name, value in given.items()}
    try:
        return kind(**made)
    except ValueError as error:
        raise BadConfig(f"{where or 'the configuration'}: {error}") from error


def _convert(kind: Any, value: Any, where: str) -> Any:
    origin, arguments = typing.get_origin(kind), typing.get_args(kind)
    if dataclasses.is_dataclass(kind):
        return build(typing.cast("type[Any]", kind), value, where)
    if origin is types.UnionType:
        if value is None and type(None) in arguments:
            return None
        return _convert(next(a for a in arguments if a is not type(None)), value, where)
    if origin is tuple and isinstance(value, list | tuple):
        items = typing.cast("list[Any]", value)
        return tuple(_convert(arguments[0], v, f"{where}[{i}]") for i, v in enumerate(items))
    if origin is dict and isinstance(value, Mapping):
        pairs = typing.cast("Mapping[str, Any]", value)
        return {str(k): _convert(arguments[1], v, f"{where}.{k}") for k, v in pairs.items()}
    if origin is typing.Literal:
        if value in arguments:
            return value
        raise BadConfig(f"{where} must be {' or '.join(map(repr, arguments))}, not {value!r}")
    if kind is Any:
        return value
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    # A bool counts as an int in Python, but `true` is not a number of steps.
    if isinstance(value, kind) and (kind is bool or not isinstance(value, bool)):
        return value
    raise BadConfig(f"{where} must be {getattr(kind, '__name__', kind)}, not {value!r}")
