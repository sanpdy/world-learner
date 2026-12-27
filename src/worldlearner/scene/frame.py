"""What a world tells its viewers: which entities exist, where they are and what just happened.

Lengths are metres, angles are radians, x points right, y away and z up. How it looks is up to the
viewer: it may draw the shapes, or put a sprite or a character in their place. Colors are only a
wish, and each viewer has its own shade of them.
"""

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, Literal, NamedTuple, Protocol, cast, get_args, runtime_checkable

import numpy as np

type Floats = np.ndarray[Any, np.dtype[np.float32]]
type Integers = np.ndarray[Any, np.dtype[np.int32]]
type Bytes = np.ndarray[Any, np.dtype[np.uint8]]
type Vector = tuple[float, float, float]

NOBODY = -1

Form = Literal["box", "sphere", "capsule", "cylinder"]
Ground = Literal["tiles", "grass", "sand", "snow", "stone"]
Color = Literal["gray", "white", "red", "blue", "gold", "green", "orange", "purple", "dark"]


class Shape(NamedTuple):
    """One solid, fixed to its entity.

    `size` holds full lengths: a box has x, y and z. The others have a diameter first, and a capsule
    or cylinder then has its whole length, along z.
    """

    form: Form
    size: tuple[float, ...]
    position: Vector = (0.0, 0.0, 0.0)


class Value(NamedTuple):
    """A number that changes, such as health, with its usual range so that it can be a bar."""

    name: str
    low: float = 0.0
    high: float = 1.0
    options: tuple[str, ...] = ()
    """What the numbers 0, 1, 2, ... mean, if they stand for words, such as names."""
    of: str = ""
    """The number names another entity of this kind, such as a friend, or is -1 for nobody."""


type Picture = tuple[str, ...]
"""A small drawing: rows from top to bottom, with a letter for each pixel. `SceneDescription.colors`
says what the letters mean. A dot is empty, and 1 and 2 are the light and the dark color of the side
that something belongs to."""


class Model(NamedTuple):
    """A 3D model to draw in place of the shapes, if whoever watches has one of this name.

    Models are files of the person who watches, and no part of the world. So give shapes as well.
    A model stands on the ground at its origin and looks along x.
    """

    name: str
    part: str = ""
    """Draw only this piece of it, without those that other kinds draw. COVERED draws nothing."""
    scale: float = 0.0
    """0 makes it as high as the shapes are."""
    turn: float = 0.0
    """Radians to the left, if it looks another way than along x."""
    at: Vector = (0.0, 0.0, 0.0)
    """How far to move it, in metres."""


COVERED = "-"
"""The `Model.part` of a kind that other kinds draw already."""


class Past(NamedTuple):
    """What viewers remember about the entities of a kind, also when they are gone.

    All of these are names of its values. The first two make a family tree.
    """

    parents: tuple[str, ...] = ()
    """Those that name its parents. They have to be right when it appears."""
    partner: str = ""
    """The one that names whom it is married to, or the like."""
    leader: str = ""
    """The one that names who leads it, if it stands for many, such as a kingdom."""
    size: str = ""
    """The one that says how large it is. It is drawn over time, next to all others."""


@dataclasses.dataclass(frozen=True)
class Kind:
    """What entities of one sort have in common."""

    name: str
    shapes: tuple[Shape, ...] = ()
    values: tuple[Value, ...] = ()
    color: Color | None = None
    """Without one, the viewer picks."""
    pictures: tuple[Picture, ...] = ()
    """For worlds with layers: how it looks, and then the steps of its walk, if it has any."""
    side: str = ""
    """The value that says which side it belongs to: a tile of the layer that shows areas."""
    look: str = ""
    """The value that says which of several looks it has. Each has as many pictures as the others,
    one after the other in `pictures`."""
    looks: int = 1
    model: Model | None = None
    """A 3D model to draw instead of the shapes, where there is one."""
    past: Past | None = None
    """What to remember about it. Without this, whoever is gone is forgotten."""

    def __post_init__(self) -> None:
        if self.color not in (None, *get_args(Color)):
            known = ", ".join(get_args(Color))
            raise ValueError(f"{self.name} cannot be {self.color!r}. The colors are {known}")
        for what, value in (("side", self.side), ("look", self.look)):
            if value and value not in {value.name for value in self.values}:
                raise ValueError(
                    f"{self.name}: {what} names {value}, which is not one of its values"
                )
        if self.past:
            of = {value.name: value.of for value in self.values}
            for name in (*self.past.parents, self.past.partner):
                if name and of.get(name) != self.name:
                    raise ValueError(f"{self.name}: past names {name!r}, no Value(of={self.name})")
            if self.past.leader and not of.get(self.past.leader):
                raise ValueError(f"{self.name}: past names {self.past.leader!r}, no Value(of=...)")
            if self.past.size and self.past.size not in of:
                raise ValueError(f"{self.name}: past names {self.past.size!r}, no Value")
        if self.looks < 1 or len(self.pictures) % self.looks:
            raise ValueError(f"{self.name}: {len(self.pictures)} pictures for {self.looks} looks")


class Tile(NamedTuple):
    """What a square of a layer can be."""

    name: str
    color: str = ""
    """As #rrggbb. A square without a color shows what is below."""
    height: int = 0
    """Higher ground throws a shadow on lower ground. Below 0 it is water, and it moves."""
    pictures: tuple[Picture, ...] = ()
    """What stands there, and variants of it. They may be larger than the square, and then reach
    above it."""


@dataclasses.dataclass(frozen=True)
class Layer:
    """A map of squares, spread evenly from `low` to `high` as seen from above."""

    name: str
    columns: int
    rows: int
    tiles: tuple[Tile, ...]
    look: Literal["ground", "things", "areas", "effects"] = "ground"
    """The ground itself, things that stand on it, who owns it, shown by borders, or things that
    move all the time, such as fire, whose pictures follow one another."""

    def __post_init__(self) -> None:
        if not 0 < len(self.tiles) <= 256:
            raise ValueError(f"the layer {self.name} needs from 1 to 256 tiles")
        if self.columns < 1 or self.rows < 1:
            raise ValueError(f"the layer {self.name} has no squares")


@dataclasses.dataclass(frozen=True)
class SceneDescription:
    """What stays the same for the whole life of a world. Sent once."""

    dimensions: Literal[2, 3]
    """With 2, everything happens in one plane: x and z, or x and y if it is seen from above."""
    seconds_per_tick: float
    low: Vector
    high: Vector
    """The corners of the space worth looking at."""
    kinds: tuple[Kind, ...]
    numbers: tuple[Value, ...] = ()
    """Numbers about the world as a whole, such as the score."""
    seen_from: Literal["side", "above"] = "side"
    """Where a viewer looks from at first."""

    follow: str = ""
    """The kind that viewers should keep in sight, if its first one moves about."""

    layers: tuple[Layer, ...] = ()
    """Maps of squares, from the lowest to the highest. Only for scenes that are seen from above."""
    colors: Mapping[str, str] = dataclasses.field(default_factory=dict[str, str])
    """The letters in pictures, as #rrggbb."""
    ground: Ground = "tiles"
    """What everything stands on. With "tiles" it is a quiet floor indoors, or else outdoors."""

    def __post_init__(self) -> None:
        if self.layers and self.seen_from != "above":
            raise ValueError("a scene with layers must be seen from above")
        drawn = [(kind.name, kind.pictures) for kind in self.kinds]
        drawn += [(tile.name, tile.pictures) for layer in self.layers for tile in layer.tiles]
        for name, pictures in drawn:
            for picture in pictures:
                if len({len(row) for row in picture}) != 1:
                    raise ValueError(f"a picture of {name} has rows of different lengths")
                if unknown := set("".join(picture)) - {".", "1", "2"} - set(self.colors):
                    raise ValueError(f"a picture of {name} uses {sorted(unknown)}, without colors")
        for kind in self.kinds:
            for value in kind.values:
                if value.of and value.of not in {other.name for other in self.kinds}:
                    raise ValueError(f"{kind.name}: {value.name} names a {value.of}, but no Kind")
        if self.follow and self.follow not in {kind.name for kind in self.kinds}:
            raise ValueError(f"follow: there is no Kind {self.follow}")
        if self.ground not in get_args(Ground):
            raise ValueError(f"ground is one of {', '.join(get_args(Ground))}, not {self.ground!r}")
        if self.seen_from not in ("side", "above"):
            raise ValueError(f"seen_from is 'side' or 'above', not {self.seen_from!r}")

    @property
    def width(self) -> int:
        """How many values each row of `SceneFrame.values` has."""
        return max((len(kind.values) for kind in self.kinds), default=0)

    @property
    def squares(self) -> int:
        """How many there are in all layers together."""
        return sum(layer.columns * layer.rows for layer in self.layers)

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, given: Mapping[str, Any]) -> "SceneDescription":
        def values(rows: Sequence[Sequence[Any]]) -> tuple[Value, ...]:
            made = (Value(*row) for row in rows)
            return tuple(value._replace(options=tuple(value.options)) for value in made)

        kinds: list[Kind] = []
        for kind in given["kinds"]:
            shapes = tuple(Shape(f, tuple(size), _vector(at)) for f, size, at in kind["shapes"])
            if unknown := {shape.form for shape in shapes} - set(get_args(Form)):
                raise ValueError(f"unknown shapes: {sorted(unknown)}")
            kinds.append(
                Kind(
                    kind["name"],
                    shapes,
                    values(kind["values"]),
                    kind.get("color"),
                    _pictures(kind.get("pictures", ())),
                    kind.get("side", ""),
                    kind.get("look", ""),
                    kind.get("looks", 1),
                    _model(kind.get("model")),
                    _past(kind.get("past")),
                )
            )
        layers = tuple(
            Layer(
                layer["name"],
                layer["columns"],
                layer["rows"],
                tuple(
                    Tile(name, color, height, _pictures(drawn))
                    for name, color, height, drawn in layer["tiles"]
                ),
                layer["look"],
            )
            for layer in given.get("layers", ())
        )
        return cls(
            given["dimensions"],
            given["seconds_per_tick"],
            _vector(given["low"]),
            _vector(given["high"]),
            tuple(kinds),
            values(given["numbers"]),
            given.get("seen_from", "side"),
            given.get("follow", ""),
            layers,
            given.get("colors", {}),
            given.get("ground", "tiles"),
        )


def _pictures(given: Sequence[Sequence[str]]) -> tuple[Picture, ...]:
    return tuple(tuple(picture) for picture in given)


def _model(given: Sequence[Any] | None) -> Model | None:
    if given is None:
        return None
    name, part, scale, turn, at = given
    return Model(name, part, scale, turn, _vector(at))


def _past(given: Sequence[Any] | None) -> Past | None:
    if given is None:
        return None
    parents, *others = given
    return Past(tuple(parents), *others)


def _vector(given: Sequence[float]) -> Vector:
    x, y, z = given
    return x, y, z


class SceneEvent(NamedTuple):
    """Something that happened at one tick, such as "hit", "born" or "said"."""

    tick: int
    name: str
    who: int = NOBODY
    other: int = NOBODY
    text: str = ""
    small: bool = False
    """It matters only to those who follow `who` or `other`."""


@dataclasses.dataclass(frozen=True)
class SceneFrame:
    """Everything in one world at one tick, with a row for each entity.

    A frame needs no other frame to be understood, so any of them can be skipped.
    """

    episode: int
    tick: int
    entity: Integers
    """Stays with an entity for as long as it exists, and is not used again in the episode."""
    kind: Integers
    """Which of the description's kinds it is."""
    position: Floats
    """`[entities, 3]`"""
    rotation: Floats
    """`[entities, 4]`: a unit quaternion, w first."""
    values: Floats
    """`[entities, description.width]`: the values of its kind, in order, and then zeros."""
    numbers: Floats
    events: tuple[SceneEvent, ...] = ()
    final: bool = False
    """The episode ends with this frame."""
    cells: Bytes = dataclasses.field(default_factory=lambda: np.zeros(0, np.uint8))
    """Which of its tiles each square is: layer after layer, each from the lowest y and x."""

    def check(self, description: SceneDescription) -> None:
        """Raise `ValueError` if the frame does not fit the description."""
        count = len(self.entity)
        for name, dtype, shape in (
            ("entity", np.int32, (count,)),
            ("kind", np.int32, (count,)),
            ("position", np.float32, (count, 3)),
            ("rotation", np.float32, (count, 4)),
            ("values", np.float32, (count, description.width)),
            ("numbers", np.float32, (len(description.numbers),)),
        ):
            array = cast("Floats", getattr(self, name))
            if array.dtype != dtype or array.shape != shape:
                raise ValueError(
                    f"tick {self.tick}: {name} is {array.dtype} {array.shape}, "
                    f"expected {np.dtype(dtype)} {shape}"
                )
            if not np.isfinite(array).all():
                raise ValueError(f"tick {self.tick}: {name} has a number that is not finite")
        if self.cells.dtype != np.uint8 or self.cells.shape != (description.squares,):
            raise ValueError(
                f"tick {self.tick}: cells is {self.cells.dtype} {self.cells.shape}, "
                f"expected uint8 ({description.squares},)"
            )
        start = 0
        for layer in description.layers:
            end = start + layer.columns * layer.rows
            if self.cells[start:end].max() >= len(layer.tiles):
                raise ValueError(f"tick {self.tick}: {layer.name} has a tile that is not described")
            start = end
        if len(np.unique(self.entity)) != count:
            raise ValueError(f"tick {self.tick}: two entities have the same identity")
        if ((self.kind < 0) | (self.kind >= len(description.kinds))).any():
            raise ValueError(f"tick {self.tick}: an entity is of a kind that was not described")


class SceneSource(Protocol):
    """How an environment shows its worlds. It costs nothing for worlds that nobody watches."""

    @property
    def description(self) -> SceneDescription: ...

    def watch(self, worlds: Sequence[int]) -> None:
        """Publish these worlds, and no others, from the next step or reset on."""
        ...

    def frames(self) -> Sequence[tuple[int, SceneFrame]]:
        """World and frame, for each world that is watched, from the last step or reset only.

        When an episode ended in that step, there are two: how it ended, which is `final`, and how
        the next one starts.
        """
        ...


@runtime_checkable
class HasScene(Protocol):
    def scene(self) -> SceneSource | None:
        """None if this environment has no picture."""
        ...


def scene_of(env: object) -> SceneSource | None:
    """The scene of an environment, if it has one."""
    return env.scene() if isinstance(env, HasScene) else None
