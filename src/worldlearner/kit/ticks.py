"""The plumbing of a world that moves in ticks, so that its own code holds only the rules.

It suits games with one player, opponents or teams. With `acting` they take turns, and with
`present` agents are born and die while the world goes on.

Many copies of the world run at once, as rows of the same tensors. Every tensor starts with the
dimension `worlds`, and what belongs to an agent continues with `slots`, the agents of its group.
Rules are written for all of them together, with `torch.where` instead of `if`.
"""

import dataclasses
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple, cast

import numpy as np
import torch
from torch import Tensor

from worldlearner.core import EMPTY, EnvSpec, GroupSpec, Outcome, Power, Ready, Step, Tensors
from worldlearner.scene import NOBODY, SceneDescription, SceneEvent, SceneFrame, SceneSource


class Happened(NamedTuple):
    """What one tick led to."""

    reward: Mapping[str, Tensors]
    """For each group, every reward term it declares, shaped `[worlds, slots]`."""
    over: Tensor
    """`[worlds]`: the game was decided. Running out of time is added for you."""
    events: Mapping[str, Tensors] = {}
    """For each group, named moments worth marking, such as a hit. True for whom it happened to."""
    failed: Tensor | None = None
    """`[worlds]`: the simulation broke down. The episode ends, and nothing is learned from it."""


class Told(NamedTuple):
    """Something worth telling. Without more than the first two, a plain pair does as well."""

    what: str
    """What sort of news it is, such as wedding."""
    text: str
    who: tuple[str, int] | None = None
    """Whom it is about: the kind and the id of a `Body`. The Studio then shows it in the story of
    that body, and finds it with a click."""
    other: tuple[str, int] | None = None
    small: bool = False
    """It matters only to those who follow the life of `who` or `other`."""


class Body(NamedTuple):
    """One thing to draw. An agent is the body whose kind is its group and whose id is its slot."""

    kind: str
    id: int
    """Give a thing that reappears elsewhere a new id, or it seems to fly there."""
    x: float
    z: float
    y: float = 0.0
    turn: float = 0.0
    """Radians. Above 0 it leans to the right. In 3D or seen from above, it turns to the left."""
    values: tuple[float, ...] = ()
    rotation: tuple[float, float, float, float] | None = None
    """Any rotation, as a unit quaternion with w first. Replaces `turn`."""


class Dice:
    """Random numbers that depend only on a world's own seed, episode and tick.

    So an episode can be repeated exactly, whatever happens in the worlds beside it. Always draw
    for every world, and choose afterwards with `torch.where` where the number is used.
    """

    def __init__(self, seeds: Tensor, episode: Tensor, tick: Tensor) -> None:
        self._key = _mix(_mix(_mix(seeds) + episode) + tick)
        self._draws = 0

    def uniform(self, low: float, high: float, *size: int) -> Tensor:
        """Numbers from `low` to `high`, shaped `[worlds, *size]`."""
        return low + (high - low) * (self._bits(size) >> 40).float() / 2**23

    def whole(self, count: int, *size: int) -> Tensor:
        """Whole numbers from 0 to `count - 1`, shaped `[worlds, *size]`."""
        return self._bits(size) % count

    def _bits(self, size: tuple[int, ...]) -> Tensor:
        self._draws += 1
        place = torch.arange(math.prod(size), device=self._key.device)
        mixed = _mix(_mix(self._key + self._draws)[:, None] + place)
        return (mixed & (2**63 - 1)).view(len(self._key), *size)


def _mix(value: Tensor) -> Tensor:
    """SplitMix64: numbers that are close together end up far apart. Overflow is intended."""
    value = value - 0x61C8864680B583EB
    value = (value ^ _right(value, 30)) * -0x40A7B892E31B1A47
    value = (value ^ _right(value, 27)) * -0x6B2FB644ECCEEE15
    return value ^ _right(value, 31)


def _right(value: Tensor, places: int) -> Tensor:
    return (value >> places) & (2 ** (64 - places) - 1)


def best_device(wanted: str, worlds: int) -> str:
    """What "auto" means: the GPU, if there is one and enough worlds to keep it busy."""
    if wanted != "auto":
        return wanted
    return "cuda" if worlds >= 512 and torch.cuda.is_available() else "cpu"


class Spot(NamedTuple):
    """Where a power is used."""

    world: int
    x: float
    y: float
    size: float


_TAKEN = {
    *("_powers", "_waiting", "_events"),
    *("_scripted", "_limit", "_scene", "_ticks", "_episode", "_seeds"),
    *("_state", "_shapes", "_who", "_count"),
}
"""What a TickWorld keeps for itself, and what a world therefore cannot call its own."""


class TickWorld[S](ABC):
    """Fill in `start`, `tick`, `see` and `draw`.

    `S` is a dataclass with everything that changes during an episode, as tensors.
    """

    def __init__(
        self,
        worlds: int,
        groups: Mapping[str, GroupSpec],
        scene: SceneDescription,
        *,
        max_ticks: int,
        device: str = "cpu",
        repeatable: bool = True,
        scripted: Mapping[str, Callable[[S, Dice], Mapping[str, Tensors]]] | None = None,
        powers: Mapping[Power, Callable[[S, Spot, Dice], None]] | None = None,
    ) -> None:
        """`powers` are what a person can do while they watch the world live: each changes the state
        at a place, between two ticks.

        `scripted` names players with fixed rules, the weakest first. Each is a function of the
        state and of dice, and returns an action for every agent. The learner can play against
        them, and be measured by them.
        """
        self.num_worlds, self.device = worlds, torch.device(best_device(device, worlds))
        module = type(self).__module__.split(".")
        name = module[-2] if len(module) > 1 else module[0]  # the folder of the world
        self._scripted = dict(scripted or {})
        self._powers = {power.name: (power, act) for power, act in (powers or {}).items()}
        self._waiting: list[tuple[str, Spot]] = []
        self._events: Mapping[str, Tensors] = {}
        self.spec = EnvSpec(
            name, dict(groups), max_ticks, 2 * repeatable, scripted=tuple(self._scripted)
        )
        self._limit = max_ticks
        self._scene = _Scene(scene, groups)

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        mine = {name for name in vars(cls) if name.startswith("_") and not name.startswith("__")}
        if taken := mine & (set(vars(TickWorld)) | _TAKEN):
            raise TypeError(f"{', '.join(sorted(taken))}: TickWorld uses this name itself")

    @property
    def ticks(self) -> Tensor:
        """`[worlds]`: how many ticks each episode has lasted."""
        return self._ticks

    @abstractmethod
    def start(self, dice: Dice) -> S:
        """How an episode begins, for all worlds. Only those that need it now will use it."""

    @abstractmethod
    def tick(self, s: S, act: Mapping[str, Tensors], dice: Dice) -> Happened:
        """Move everything one tick further, by giving the fields of `s` new tensors."""

    @abstractmethod
    def see(self, s: S) -> Mapping[str, Tensors]:
        """What each group observes, as its fields declare."""

    @abstractmethod
    def draw(self, s: S, world: int) -> Sequence[Body]:
        """What one world looks like."""

    def legal(self, s: S) -> Mapping[str, Tensors]:
        """For discrete actions: which options are allowed. By default all of them."""
        return {}

    def present(self, s: S) -> Mapping[str, Tensor]:
        """Which slots have somebody in them, `[worlds, slots]`. By default all of them.

        Whoever is no longer present after a tick has died, and whoever is there for the first time
        was born. A slot must stay empty for a tick before the next one is born into it. When nobody
        is left, the episode ends.
        """
        return {}

    def acting(self, s: S) -> Mapping[str, Tensor]:
        """Who must choose an action now, `[worlds, slots]`. By default everybody who is present.

        The others wait: what they send is ignored, and they still earn rewards.
        """
        return {}

    def numbers(self, s: S, world: int) -> Sequence[float]:
        """The scene's `numbers`, such as the score."""
        return ()

    def tell(self, s: S, world: int) -> Sequence[tuple[str, str] | Told]:
        """What was worth telling in the last tick: what sort of news it is, and a sentence.

        With `Told`, also whom it is about.
        """
        return ()

    def layers(self, s: S, world: int) -> Sequence[Tensor]:
        """For scenes with layers: which tile each square is, `[rows, columns]` for each layer."""
        return ()

    # From here on, what the contract in worldlearner.core asks for.

    def scene(self) -> SceneSource:
        return self._scene

    def close(self) -> None:  # noqa: B027
        """Nothing to clean up, unless a world adds something."""

    @property
    def powers(self) -> Sequence[Power]:
        return [power for power, _ in self._powers.values()]

    def wield(self, name: str, world: int, x: float, y: float, size: float) -> None:
        if name not in self._powers:
            known = ", ".join(self._powers) or "none"
            raise LookupError(f"{self.spec.name} has no power {name}, only {known}")
        self._waiting.append((name, Spot(world, x, y, size)))

    @property
    def happened(self) -> Mapping[str, Tensors]:
        return self._events

    def figures(self, world: int) -> Mapping[str, float]:
        names = [value.name for value in self._scene.description.numbers]
        return dict(zip(names, self.numbers(self._state, world), strict=True))

    def endless(self) -> None:
        self._limit = 2**62

    def play_as(self, name: str) -> Mapping[str, Tensors]:
        # Other numbers than those that the world itself draws in this tick.
        return self._scripted[name](self._state, Dice(~self._seeds, self._episode, self._ticks))

    def reset(self, seeds: Tensor) -> Mapping[str, Ready]:
        self._seeds = seeds.clone()
        self._ticks, self._episode = torch.zeros_like(seeds), torch.zeros_like(seeds)
        self._state = self.start(Dice(self._seeds, self._episode, self._ticks))
        self._shapes = self._measure(self._state)
        # Who is in each slot, and how many there have been in each world.
        self._who = {
            name: torch.full((self.num_worlds, group.slots), EMPTY, device=self.device)
            for name, group in self.spec.groups.items()
        }
        self._count = {name: torch.zeros_like(seeds) for name in self.spec.groups}
        everyone = torch.ones(self.num_worlds, dtype=torch.bool, device=self.device)
        first = self._welcome(self._present("start()"), everyone)
        self._scene.clear()
        self._show(self._scene.watched, None, None, self._who)
        return self._ready(self._observe(), first)

    def keep(self) -> Tensors:
        kept = {f"state.{name}": getattr(self._state, name) for name in self._shapes}
        kept |= {"seeds": self._seeds, "ticks": self._ticks, "episode": self._episode}
        for name in self.spec.groups:
            kept |= {f"who.{name}": self._who[name], f"count.{name}": self._count[name]}
        return {name: value.clone() for name, value in kept.items()}

    def go_on(self, kept: Tensors) -> Mapping[str, Ready]:
        self.reset(kept["seeds"].to(self.device))  # to have something to compare with
        mine = self.keep()
        if different := sorted(set(mine) ^ set(kept)):
            raise ValueError(f"the world was saved under other rules: {', '.join(different)}")
        for name, value in mine.items():
            there = kept[name]
            if (there.shape, there.dtype) != (value.shape, value.dtype):
                raise ValueError(f"the world was saved under other rules: {name} has changed")
        kept = {name: value.to(self.device, copy=True) for name, value in kept.items()}
        for name in self._shapes:
            setattr(self._state, name, kept[f"state.{name}"])
        self._ticks, self._episode = kept["ticks"], kept["episode"]
        self._who = {name: kept[f"who.{name}"] for name in self.spec.groups}
        self._count = {name: kept[f"count.{name}"] for name in self.spec.groups}
        self._scene.clear()
        self._show(self._scene.watched, None, None, self._who)
        # Nobody who decides remembers anything from before.
        return self._ready(self._observe(), {n: who != EMPTY for n, who in self._who.items()})

    def step(self, actions: Mapping[str, Tensors]) -> Step:
        self._ticks = self._ticks + 1
        dice = Dice(self._seeds, self._episode, self._ticks)
        happened = self.tick(self._state, actions, dice)
        self._events = happened.events
        for name, spot in self._waiting:
            self._powers[name][1](self._state, spot, dice)
        self._waiting.clear()
        self._check_state("tick()", self._state)
        over = self._expect(happened.over, "tick(): over", (self.num_worlds,), torch.bool)
        before, here = self._who, self._present("tick()")
        empty = torch.stack([~now.any(1) for now in here.values()]).all(0)
        over = over | empty
        late = (self._ticks >= self._limit) & ~over
        failed = torch.zeros_like(over)
        if happened.failed is not None:
            failed = self._expect(happened.failed, "tick(): failed", (self.num_worlds,), torch.bool)
        ended = over | late | failed
        seen = self._observe()
        outcome = {
            name: self._outcome(name, group, happened, over | failed, late, seen[name], here[name])
            for name, group in self.spec.groups.items()
        }
        first = self._welcome(here, torch.zeros_like(ended))
        self._scene.clear()
        self._show(self._scene.watched, ended, happened, before)
        if ended.any():
            self._episode = self._episode + ended
            self._ticks = self._ticks.masked_fill(ended, 0)
            fresh = self.start(Dice(self._seeds, self._episode, self._ticks))
            self._check_state("start()", fresh)
            for name, shape in self._shapes.items():
                chosen = ended.view(-1, *[1] * (len(shape) - 1))
                value = getattr(fresh, name).where(chosen, getattr(self._state, name))
                setattr(self._state, name, value)
            seen = self._observe()
            new = self._welcome(self._present("start()"), ended)
            first = {name: first[name] | new[name] for name in first}
            if self._scene.watched:
                again = [w for w in self._scene.watched if bool(ended[w])]
                self._show(again, None, None, self._who)
        return Step(
            outcome,
            self._ready(seen, first),
            ended,
            failed.long(),
            self._ticks.clone(),
        )

    def _outcome(
        self,
        name: str,
        group: GroupSpec,
        happened: Happened,
        over: Tensor,
        late: Tensor,
        seen: Tensors,
        here: Tensor,
    ) -> Outcome:
        shape = (self.num_worlds, group.slots)
        was = self._who[name] != EMPTY
        given = happened.reward.get(name, {})
        if set(given) != set(group.reward_terms):
            raise ValueError(
                f"tick(): the rewards of {name} are {sorted(given)}, but its GroupSpec declares "
                f"{sorted(group.reward_terms)}"
            )
        terms = torch.stack(
            [
                self._expect(given[t], f"tick(): the reward {t} of {name}", shape, None).float()
                for t in group.reward_terms
            ],
            -1,
        ).where(was[..., None], 0)
        return Outcome(
            self._who[name],
            terms.sum(-1),
            terms,
            was & (over[:, None] | ~here),
            was & here & late[:, None],
            seen,
            was & here,
        )

    def _present(self, where: str) -> dict[str, Tensor]:
        """Who the world says is there now."""
        given = self.present(self._state)
        here: dict[str, Tensor] = {}
        for name, group in self.spec.groups.items():
            shape = (self.num_worlds, group.slots)
            everybody = torch.ones(shape, dtype=torch.bool, device=self.device)
            what = f"present() after {where}: {name}"
            here[name] = self._expect(given.get(name, everybody), what, shape, torch.bool)
        return here

    def _welcome(self, here: Mapping[str, Tensor], fresh: Tensor) -> dict[str, Tensor]:
        """Give newcomers an identity, and return who they are. In `fresh` worlds all are new."""
        first: dict[str, Tensor] = {}
        for name, now in here.items():
            who = self._who[name]
            new = now & ((who == EMPTY) | fresh[:, None])
            number = self._count[name][:, None] + new.cumsum(1) - 1
            self._who = {**self._who, name: number.where(new, who.where(now, EMPTY))}
            self._count[name] = self._count[name] + new.sum(1)
            first[name] = new
        return first

    def _ready(self, seen: Mapping[str, Tensors], first: Mapping[str, Tensor]) -> dict[str, Ready]:
        legal, acting = self.legal(self._state), self.acting(self._state)
        ready: dict[str, Ready] = {}
        for name, group in self.spec.groups.items():
            active = self._who[name] != EMPTY
            if name in acting:
                shape = (self.num_worlds, group.slots)
                active = active & self._expect(acting[name], f"acting(): {name}", shape, torch.bool)
            ready[name] = Ready(seen[name], active, self._who[name], first[name], legal.get(name))
        return ready

    def _observe(self) -> Mapping[str, Tensors]:
        seen = self.see(self._state)
        for name, group in self.spec.groups.items():
            given = seen.get(name, {})
            if set(given) != set(group.observation):
                raise ValueError(
                    f"see(): {name} gets {sorted(given)}, but its GroupSpec declares "
                    f"{sorted(group.observation)}"
                )
            for part, field in group.observation.items():
                shape = (self.num_worlds, group.slots, *field.shape)
                self._expect(given[part], f"see(): {name}.{part}", shape, field.dtype)
        return seen

    def _expect(
        self, value: Tensor, what: str, shape: tuple[int, ...], dtype: torch.dtype | None
    ) -> Tensor:
        if tuple(value.shape) != shape:
            raise ValueError(f"{what} has the shape {tuple(value.shape)}, expected {shape}")
        if dtype is not None and value.dtype != dtype:
            raise ValueError(f"{what} is {value.dtype}, expected {dtype}")
        return value

    def _measure(self, state: S) -> dict[str, tuple[int, ...]]:
        if not dataclasses.is_dataclass(state):
            raise ValueError("start() must return a dataclass with tensors")
        shapes: dict[str, tuple[int, ...]] = {}
        for field in dataclasses.fields(state):
            value: object = getattr(state, field.name)
            if not isinstance(value, Tensor) or value.shape[:1] != (self.num_worlds,):
                has = tuple(value.shape) if isinstance(value, Tensor) else type(value).__name__
                raise ValueError(
                    f"start(): {field.name} is {has}, expected a tensor that starts with the "
                    f"dimension worlds, which is {self.num_worlds}"
                )
            shapes[field.name] = tuple(value.shape)
        return shapes

    def _check_state(self, where: str, state: S) -> None:
        for name, shape in self._shapes.items():
            now = tuple(cast("Tensor", getattr(state, name)).shape)
            if now != shape:
                raise ValueError(
                    f"{where}: {name} went from the shape {shape} to {now}. Tensors of different "
                    "shapes were combined; [:, None] adds a dimension of 1"
                )

    def _show(
        self,
        worlds: Sequence[int],
        ended: Tensor | None,
        happened: Happened | None,
        before: Mapping[str, Tensor],
    ) -> None:
        """`before` says who was in each slot before the tick, for what happened to the dead."""
        for world in worlds:
            now = {k: cast("list[int]", v[world].tolist()) for k, v in self._who.items()}
            was = {k: cast("list[int]", v[world].tolist()) for k, v in before.items()}
            self._scene.add(
                world,
                int(self._episode[world]),
                int(self._ticks[world]),
                self.draw(self._state, world),
                self.numbers(self._state, world),
                happened.events if happened else {},
                ended is not None and bool(ended[world]),
                now,
                {
                    k: [n if n != EMPTY else o for n, o in zip(now[k], was[k], strict=True)]
                    for k in now
                },
                self.layers(self._state, world),
                self.tell(self._state, world) if happened else (),
            )


class _Scene:
    """Turns bodies into the frames that viewers understand."""

    def __init__(self, description: SceneDescription, groups: Mapping[str, GroupSpec]) -> None:
        self.description, self.watched = description, list[int]()
        self._kinds = {kind.name: i for i, kind in enumerate(description.kinds)}
        if missing := set(groups) - set(self._kinds):
            raise ValueError(f"the scene has no Kind for the agents {', '.join(sorted(missing))}")
        self._links = [
            [(place, value.of) for place, value in enumerate(kind.values) if value.of]
            for kind in description.kinds
        ]
        """For each kind, which of its values name another body, and of which kind."""
        self._frames: list[tuple[int, SceneFrame]] = []

    def watch(self, worlds: Sequence[int]) -> None:
        self.watched = list(worlds)

    def frames(self) -> Sequence[tuple[int, SceneFrame]]:
        return self._frames

    def clear(self) -> None:
        self._frames = []

    def _cells(self, layers: Sequence[Tensor]) -> np.ndarray[Any, np.dtype[np.uint8]]:
        given = [tuple(layer.shape) for layer in layers]
        expected = [(layer.rows, layer.columns) for layer in self.description.layers]
        if given != expected:
            raise ValueError(f"layers() has the shapes {given}, expected {expected}")
        if not layers:
            return np.zeros(0, np.uint8)
        together = torch.cat([layer.flatten().to(torch.uint8) for layer in layers])
        return together.cpu().numpy()

    def _entity(self, kind: str, number: int) -> int:
        return number * len(self._kinds) + self._kinds[kind]

    def add(
        self,
        world: int,
        episode: int,
        tick: int,
        bodies: Sequence[Body],
        numbers: Sequence[float],
        happened: Mapping[str, Tensors],
        final: bool,
        here: Mapping[str, Sequence[int]],
        known: Mapping[str, Sequence[int]],
        layers: Sequence[Tensor] = (),
        told: Sequence[tuple[str, str] | Told] = (),
    ) -> None:
        """`here` holds the agents in their slots, and `known` also those who died in this tick."""
        if unknown := {b.kind for b in bodies} - set(self._kinds):
            raise ValueError(f"draw(): the scene has no Kind {', '.join(sorted(unknown))}")

        def find(kind: str, number: int, among: Mapping[str, Sequence[int]]) -> int:
            """The entity of a body, or NOBODY if there is none."""
            if number < 0:
                return NOBODY
            who = among[kind][number] if kind in among else number
            return NOBODY if who == EMPTY else self._entity(kind, who)

        entity: list[int] = []
        for body in bodies:
            number = here[body.kind][body.id] if body.kind in here else body.id
            if number == EMPTY:
                raise ValueError(f"draw(): nobody is in slot {body.id} of {body.kind}")
            entity.append(self._entity(body.kind, number))
        values = np.zeros((len(bodies), self.description.width), np.float32)
        for row, body in enumerate(bodies):
            expected = len(self.description.kinds[self._kinds[body.kind]].values)
            if len(body.values) != expected:
                raise ValueError(
                    f"draw(): {body.kind} has {len(body.values)} values, its Kind has {expected}"
                )
            values[row, : len(body.values)] = body.values
            for place, kind in self._links[self._kinds[body.kind]]:
                values[row, place] = find(kind, int(body.values[place]), here)
        events: list[SceneEvent] = []
        for given in told:
            one = given if isinstance(given, Told) else Told(*given)
            who, other = (find(*w, known) if w else NOBODY for w in (one.who, one.other))
            events.append(SceneEvent(tick, one.what, who, other, one.text, one.small))
        for group, named in happened.items():
            for name, mask in named.items():
                for slot in cast("list[int]", mask[world].nonzero()[:, 0].tolist()):
                    number = known[group][slot]
                    who = NOBODY if number == EMPTY else self._entity(group, number)
                    events.append(SceneEvent(tick, name, who))
        upright = self.description.dimensions == 3 or self.description.seen_from == "above"
        halves = [(math.cos(b.turn / 2), math.sin(b.turn / 2)) for b in bodies]
        turns = [
            b.rotation or ((c, 0.0, 0.0, s) if upright else (c, 0.0, s, 0.0))
            for b, (c, s) in zip(bodies, halves, strict=True)
        ]
        frame = SceneFrame(
            episode,
            tick,
            entity=np.array(entity, np.int32),
            kind=np.array([self._kinds[b.kind] for b in bodies], np.int32),
            position=_rows([(b.x, b.y, b.z) for b in bodies], 3),
            rotation=_rows(turns, 4),
            values=values,
            numbers=np.array(numbers, np.float32),
            events=tuple(events),
            final=final,
            cells=self._cells(layers),
        )
        frame.check(self.description)
        self._frames.append((world, frame))


def _rows(rows: Sequence[Sequence[float]], width: int) -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.array(rows, np.float32).reshape(-1, width)
