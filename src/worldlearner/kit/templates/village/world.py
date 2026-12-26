"""A village where everybody needs food and wood, but nobody can get both alone.

This file is the whole world, and it is yours to change:

    make     the settings that can be changed without touching the code
    Village  what the villagers see, can do and are rewarded for, and what there is to draw
    State    everything that changes
    start    how a village begins
    tick     the rules, 4 times a second
    present  who is alive
    legal    what each villager can do at the moment
    see      what a villager knows
    draw     where everything is

`wl check` finds mistakes, `wl dev` shows the village while you edit it, and `wl train` teaches it.

Farmers pick berries and woodcutters cut wood. Both use up food and wood all the time, and whoever
runs out of either grows weak and dies. So they have to meet and trade: a trade happens when a
farmer and a woodcutter beside each other both offer one. Whoever has plenty can raise a child. The
old die. All farmers share one policy, and all woodcutters another.

Many villages run at once. Every tensor starts with the dimension `worlds`. The second one is the
places for `people`, first the farmers and then the woodcutters, or the `plants`, first the bushes
and then the trees. Write rules for all of them together: `torch.where(condition, a, b)`, not `if`.
Random numbers come from `dice`, never from `torch.rand`, so that everything can be repeated.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, cast

import torch
from torch import Tensor

from worldlearner.core import Between, Discrete, Field, GroupSpec, Tensors
from worldlearner.kit.blocks import nearest, stepped
from worldlearner.kit.ticks import Body, Dice, Happened, TickWorld
from worldlearner.scene import Kind, Model, SceneDescription, Shape, Value

SECOND = 4  # ticks
WIDE, DEEP = 13, 9  # squares of 1 metre
WOODS = 9  # trees stand from this column on, and bushes as far from the other side
PLANTS = 10  # of each sort
FULL = 3.0  # how much there is on a plant
CARRY = 10.0
EATEN = 0.03  # of food and of wood, per person and tick
WEAKER, STRONGER = 1 / 40, 1 / 80  # health per tick, without and with enough of both
TRADE = 2.0  # how much each gives
CHILD = 3.0  # how much food and wood a child costs
ADULT = 40  # ticks
OLD = 240  # ticks, and up to half as much again
NEAR = 1.5  # metres
REST, WORK, OFFER, RAISE = range(4)
DOING = ("nothing", "gather", "chop", "trade", "raise a child")
"""A 3D model plays the clip with this name, if it has one."""


def make(
    worlds: int,
    places: Annotated[int, Between(1, 200)] = 8,
    growth: Annotated[float, Between(0, 10)] = 1.0,
    device: Literal["auto", "cpu", "cuda"] = "auto",
) -> "Village":
    """Everything after `worlds` appears as a setting in the Studio.

    There are `places` for farmers and as many for woodcutters. `growth` is how fast plants regrow.
    """
    return Village(worlds, places, growth, device)


@dataclass
class State:
    alive: Tensor
    x: Tensor
    y: Tensor
    food: Tensor
    wood: Tensor
    health: Tensor
    """1 is healthy, and at 0 a person dies."""
    age: Tensor
    lifespan: Tensor
    offers: Tensor
    """Who offered to trade in the last tick."""
    does: Tensor
    """What everybody did in the last tick, as a place in DOING. Only for whoever watches."""
    plant_x: Tensor
    plant_y: Tensor
    stock: Tensor
    totals: Tensor
    """How many children were born, how many trades made, and how many people died of need."""


class Village(TickWorld[State]):
    def __init__(self, worlds: int, places: int, growth: float, device: str) -> None:
        self.places, self.growth = places, growth
        villager = GroupSpec(
            slots=places,
            observation={
                "me": Field((8,), meaning="place, food, wood, health, age, can raise a child, day"),
                "village": Field((2,), meaning="how many live here with my work, and the other"),
                "plants": Field((3, 3), meaning="the nearest ones I can use: where, how much"),
                "partners": Field(
                    (3, 5), meaning="the nearest with the other work: where, offers, food, wood"
                ),
            },
            action={
                "move": Discrete(("stay", "left", "right", "down", "up")),
                "do": Discrete(("rest", "work", "offer a trade", "raise a child")),
            },
            reward_terms=("well", "child", "need", "trade"),
        )
        groups = {"farmer": villager, "woodcutter": villager}
        super().__init__(worlds, groups, _scene(), max_ticks=150 * SECOND, device=device)
        self.farmer = torch.arange(2 * places, device=self.device) < places
        self.bush = torch.arange(2 * PLANTS, device=self.device) < PLANTS
        self.mine = self.farmer[:, None] == self.bush  # which plants a person can use

    def _split(self, value: Tensor) -> dict[str, Tensor]:
        """What belongs to all people, for each group."""
        return {"farmer": value[:, : self.places], "woodcutter": value[:, self.places :]}

    def start(self, dice: Dice) -> State:
        people = 2 * self.places
        zero = torch.zeros(self.num_worlds, people, device=self.device)
        half = torch.arange(people, device=self.device) % self.places < (self.places + 1) // 2
        # Each plant gets a square of its own.
        across = WIDE - WOODS
        order = [dice.uniform(0, 1, across * DEEP).argsort(1)[:, :PLANTS] for _ in range(2)]
        squares = torch.cat(order, 1)
        column = squares % across
        return State(
            alive=half.expand(self.num_worlds, -1),
            x=dice.whole(WIDE, people).float(),
            y=dice.whole(DEEP, people).float(),
            food=zero + 2,
            wood=zero + 2,
            health=zero + 1,
            age=dice.uniform(0, OLD / 2, people),
            lifespan=dice.uniform(OLD, 1.5 * OLD, people),
            offers=zero.bool(),
            does=zero.long(),
            plant_x=torch.where(self.bush, column, WIDE - 1 - column).float(),
            plant_y=(squares // across).float(),
            stock=dice.uniform(1, FULL, 2 * PLANTS),
            totals=zero[:, :3],
        )

    def present(self, s: State) -> Mapping[str, Tensor]:
        return self._split(s.alive)

    def _reachable(self, s: State) -> Tensor:
        """How far each plant is from each person, or infinity if it is of no use now."""
        far = torch.hypot(s.x[..., None] - s.plant_x[:, None], s.y[..., None] - s.plant_y[:, None])
        useful = self.mine & (far <= NEAR) & (s.stock[:, None] >= 1)
        return far.where(useful, torch.inf)

    def _partners(self, s: State, who: Tensor) -> Tensor:
        """How far apart two people are, or infinity if they cannot trade. `who` has the goods."""
        far = torch.hypot(s.x[..., None] - s.x[:, None], s.y[..., None] - s.y[:, None])
        both = who[..., None] & who[:, None] & (self.farmer[:, None] != self.farmer)
        return far.where(both & (far <= NEAR), torch.inf)

    def _can(self, s: State) -> Tensor:
        """`[worlds, people, 4]`: what each person can do now."""
        own = torch.where(self.farmer, s.food, s.wood)
        work = self._reachable(s).isfinite().any(2) & (own <= CARRY - 1)
        offer = self._partners(s, s.alive & (own >= TRADE)).isfinite().any(2)
        rich = (s.food >= CHILD + 1) & (s.wood >= CHILD + 1)
        child = rich & (s.age >= ADULT) & (~s.alive).any(1, keepdim=True)
        return torch.stack([torch.ones_like(work), work, offer, child], 2)

    def legal(self, s: State) -> Mapping[str, Tensors]:
        return {name: {"do": can} for name, can in self._split(self._can(s)).items()}

    def tick(self, s: State, act: Mapping[str, Tensors], dice: Dice) -> Happened:
        move, do = (
            torch.cat([act[g][part] for g in self.spec.groups], 1) for part in ("move", "do")
        )
        do = torch.where(s.alive, do, REST)
        before = s.alive

        # Everything is decided by where people stood when they chose.
        working = self._reachable(s).where((do == WORK)[..., None], torch.inf)
        at = working.argmin(2)
        picks = torch.zeros_like(working).scatter_(2, at[..., None], 1.0)
        picks = picks * working.isfinite().any(2, keepdim=True)
        share = (s.stock / picks.sum(1).clamp(min=1)).clamp(max=1)
        got = (picks * share[:, None]).sum(2)
        s.stock = (s.stock - (picks * share[:, None]).sum(1)).clamp(min=0)
        s.stock = (s.stock + self.growth / 20).clamp(max=FULL)

        # Two people trade if each is the nearest one to the other who also offers.
        own = torch.where(self.farmer, s.food, s.wood)
        s.offers = (do == OFFER) & (own >= TRADE)
        works = torch.where(got > 0, torch.where(self.farmer, 1, 2), 0)
        s.does = torch.where(s.offers, 3, torch.where(do == RAISE, 4, works))
        far = self._partners(s, s.offers)
        partner = far.argmin(2)
        mutual = partner.gather(1, partner) == torch.arange(far.shape[1], device=self.device)
        trades = far.isfinite().any(2) & mutual
        given = torch.where(trades, TRADE, 0.0)

        s.food = s.food + torch.where(self.farmer, got - given, given)
        s.wood = s.wood + torch.where(self.farmer, given, got - given)

        # Eat, burn wood and grow older.
        s.food = (s.food - EATEN).clamp(0, CARRY)
        s.wood = (s.wood - EATEN).clamp(0, CARRY)
        lacks = (s.food <= 0) | (s.wood <= 0)
        s.health = (s.health + torch.where(lacks, -WEAKER, STRONGER)).clamp(max=1)
        s.age = s.age + 1
        starved = before & (s.health <= 0)
        s.alive = before & ~starved & (s.age < s.lifespan)

        x, y = stepped(s.x, s.y, move, WIDE, DEEP)
        s.x, s.y = torch.where(s.alive, x, s.x), torch.where(s.alive, y, s.y)

        parent = self._births(s, s.alive & (do == RAISE), ~before, dice)

        counts = torch.stack([parent.sum(1), trades.sum(1) // 2, starved.sum(1)], 1)
        s.totals = s.totals + counts
        reward = {
            "well": 0.02 * (~lacks).float(),
            "child": parent.float(),
            "need": -starved.float(),
            # Leads the way while nobody knows yet what trading is good for.
            "trade": 0.1 * trades.float(),
        }
        parts = {name: self._split(value * before) for name, value in reward.items()}
        events = {"trade": self._split(trades), "child": self._split(parent)}
        events["died"] = self._split(before & ~s.alive)
        return Happened(
            reward={g: {name: part[g] for name, part in parts.items()} for g in self.spec.groups},
            over=torch.zeros_like(before[:, 0]),  # it ends when nobody is left, or time is up
            events={
                g: {name: event[g] for name, event in events.items()} for g in self.spec.groups
            },
        )

    def _births(self, s: State, wants: Tensor, free: Tensor, dice: Dice) -> Tensor:
        """At most one child per tick and village. Returns whose it is."""
        world = torch.arange(self.num_worlds, device=self.device)
        # The child learns the work that fewer people do, if there is a place for it.
        there = torch.stack([v.sum(1) for v in self._split(s.alive).values()], 1)
        fewer = there[:, :1] <= there[:, 1:]
        place = (free.float() * (1 + (self.farmer == fewer).float())).argmax(1)
        parent = (dice.uniform(1, 2, wants.shape[1]) * wants).argmax(1)
        born = wants.any(1) & free.any(1)

        def put(value: Tensor, new: Tensor | float) -> Tensor:
            value = value.clone()
            value[world, place] = torch.where(born, new, value[world, place])
            return value

        s.x, s.y = put(s.x, s.x[world, parent]), put(s.y, s.y[world, parent])
        s.food, s.wood = put(s.food, CHILD - 1), put(s.wood, CHILD - 1)
        s.health, s.age = put(s.health, 1.0), put(s.age, 0.0)
        s.lifespan = put(s.lifespan, dice.uniform(OLD, 1.5 * OLD, 1)[:, 0])
        s.offers = s.offers.clone()
        s.offers[world, place] &= ~born
        s.alive = s.alive.clone()
        s.alive[world, place] |= born
        whose = torch.zeros_like(wants)
        whose[world, parent] = born
        s.food, s.wood = s.food - CHILD * whose, s.wood - CHILD * whose
        return whose

    def see(self, s: State) -> Mapping[str, Tensors]:
        # Around -1 to 1, because networks learn best from numbers of that size.
        can = self._can(s)
        day = (self.ticks / (150 * SECOND))[:, None].expand_as(s.x)
        me = (
            *(2 * s.x / WIDE - 1, 2 * s.y / DEEP - 1, s.food / CARRY, s.wood / CARRY),
            *(s.health, s.age / OLD, can[..., RAISE].float(), day),
        )
        farmers, woodcutters = (v.sum(1, keepdim=True) for v in self._split(s.alive).values())
        same = torch.where(self.farmer, farmers, woodcutters) / self.places
        other = torch.where(self.farmer, woodcutters, farmers) / self.places

        ripe = self.mine & (s.stock[:, None] >= 1)
        strangers = (self.farmer[:, None] != self.farmer) & s.alive[:, None]
        seen = {
            "me": torch.stack(me, -1),
            "village": torch.stack([same, other], -1),
            "plants": nearest(3, s.x, s.y, s.plant_x, s.plant_y, ripe, s.stock / FULL, scale=5),
            "partners": nearest(
                *(3, s.x, s.y, s.x, s.y, strangers, s.offers.float(), s.food / CARRY),
                s.wood / CARRY,
                scale=5,
            ),
        }
        parts = {name: self._split(value) for name, value in seen.items()}
        return {g: {name: part[g] for name, part in parts.items()} for g in self.spec.groups}

    def draw(self, s: State, world: int) -> Sequence[Body]:
        w = world
        bodies: list[Body] = []
        for i in range(2 * PLANTS):
            x, y = _place(float(s.plant_x[w, i]), float(s.plant_y[w, i]))
            ripe = float(s.stock[w, i]) >= 1
            number = i % PLANTS
            # Each plant is turned another way, and stands like that when it grows back.
            bodies.append(Body("bush" if i < PLANTS else "trunk", number, x, 0, y, 2.4 * i))
            if ripe:
                bodies.append(Body("berries" if i < PLANTS else "leaves", number, x, 0, y, 2.4 * i))
        for i in cast("list[int]", s.alive[w].nonzero()[:, 0].tolist()):
            x, y = _place(float(s.x[w, i]), float(s.y[w, i]))
            # Beside each other if several are on one square.
            around = 2 * math.pi * i / (2 * self.places)
            x, y = x + 0.28 * math.cos(around), y + 0.28 * math.sin(around)
            values = tuple(float(v[w, i]) for v in (s.food, s.wood, s.health, s.age, s.does))
            kind = "farmer" if i < self.places else "woodcutter"
            bodies.append(Body(kind, i % self.places, x, 0, y, values=values))
        return bodies

    def numbers(self, s: State, world: int) -> Sequence[float]:
        return (float(s.alive[world].sum()), *(float(v) for v in s.totals[world]))


def _place(x: float, y: float) -> tuple[float, float]:
    return x - (WIDE - 1) / 2, y - (DEEP - 1) / 2


def _scene() -> SceneDescription:
    person = (
        Shape("capsule", (0.34, 0.8), (0, 0, 0.4)),
        Shape("sphere", (0.3,), (0, 0, 0.92)),
    )
    about = (
        Value("food", 0, CARRY),
        Value("wood", 0, CARRY),
        Value("health"),
        Value("age", 0, OLD),
        Value("doing", 0, len(DOING), DOING),
    )
    berries = ((0.3, 0.1, 0.45), (-0.25, 0.2, 0.5), (0.05, -0.32, 0.4), (-0.1, 0.0, 0.62))
    return SceneDescription(
        dimensions=3,
        seconds_per_tick=1 / SECOND,
        low=(-WIDE / 2, -DEEP / 2, 0.0),
        high=(WIDE / 2, DEEP / 2, 2.0),
        kinds=(
            Kind(
                "bush",
                (Shape("sphere", (0.7,), (0, 0, 0.25)),),
                color="green",
                model=Model("berries", "bush", 0.9),
            ),
            Kind(
                "berries",
                tuple(Shape("sphere", (0.17,), p) for p in berries),
                color="red",
                model=Model("berries", "berries", 0.9),
            ),
            Kind(
                "trunk",
                (Shape("cylinder", (0.22, 0.8), (0, 0, 0.4)),),
                color="gray",
                model=Model("tree_round", "trunk", 0.42),
            ),
            Kind(
                "leaves",
                (Shape("sphere", (1.0,), (0, 0, 1.2)), Shape("sphere", (0.7,), (0, 0, 1.7))),
                color="green",
                model=Model("tree_round", "leaves", 0.42),
            ),
            Kind("farmer", person, about, color="gold", model=Model("person")),
            Kind("woodcutter", person, about, color="blue", model=Model("person")),
        ),
        numbers=(
            Value("people", 0, 16),
            Value("born", 0, 30),
            Value("trades", 0, 100),
            Value("died_of_need", 0, 30),
        ),
        ground="grass",
    )
