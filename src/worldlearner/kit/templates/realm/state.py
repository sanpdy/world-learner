"""What there is on an island, and the arithmetic that all rules share."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from worldlearner.kit.blocks import first_come

from .maps import (
    BEACH,
    BUSH,
    GRASS,
    GREEN,
    HILLS,
    HOUSE,
    MOUNTAIN,
    NOTHING,
    PLOWED,
    RIPE,
    RUIN,
    SEA,
    STEPPE,
    STUMP,
    TOWER,
    TREE,
)

SECOND = 4  # ticks
YEAR = 16  # ticks
FAR = 96  # squares: nobody knows of anything beyond
GROWN = 12 * YEAR
THINGS = 15  # sorts of them

FOOD, WOOD, STONE = range(3)
STRONG, CLEVER, HARDY, SWIFT, FIERCE = range(5)  # what people are born with
FARMING, CRAFT, FIGHTING, KNOWLEDGE = range(4)  # what they get better at
TOOLS, TILLAGE, MASONRY, IRON, SAILING, MEDICINE = range(6)  # what kingdoms know
PEACE, ALLIANCE, WAR = range(3)
HUNGER, AGING, WARS, DISASTERS, FEUDS = range(5)  # laws, which can be switched off
CLOUD, LIGHTNING, METEOR, BLAST = range(1, 5)

ROOM = 5  # people for each house, and for the hall
REACH = 4  # squares: how far around a house the land is claimed
SHARED = 4  # maps that are the same for all: trees, bushes, rocks and deer


@dataclass
class State:
    clock: Tensor
    law: Tensor
    """`[worlds, 5]`: whether there is hunger, old age, war, disaster and feuds."""

    # The map, `[worlds, squares]`
    ground: Tensor
    thing: Tensor
    owner: Tensor
    """The kingdom counted from 1, or 0 for nobody."""
    fire: Tensor
    """For how many ticks it still burns."""
    worn: Tensor
    """How much people walk here."""
    near: Tensor
    """`[worlds, maps, rows, columns]`: how many steps it is to the next place of each sort."""

    # People, `[worlds, people]`
    alive: Tensor
    empty: Tensor
    """Whether nobody was in this place in the last tick either."""
    at: Tensor
    """The square where somebody is."""
    side: Tensor
    fed: Tensor
    health: Tensor
    load: Tensor
    """What somebody carries, counted from 1, or 0 for nothing."""
    amount: Tensor
    age: Tensor
    lifespan: Tensor
    gifts: Tensor
    """`[worlds, people, 5]`: strong, clever, hardy, swift and fierce, from 0 to 1. Inherited."""
    skills: Tensor
    """`[worlds, people, 4]`: farming, craft, fighting and knowledge, from 0 to 1. Learned."""
    folk: Tensor
    name: Tensor
    loyalty: Tensor
    sick: Tensor
    """Ticks until somebody is well again, or below 0 until they can fall ill again."""
    doing: Tensor

    # Ties between people. Whom something is about is the place of that person, or -1 for nobody.
    family: Tensor
    """Which of `words.FAMILIES`."""
    spouse: Tensor
    parents: Tensor
    """`[worlds, people, 2]`, as long as they live."""
    bond: Tensor
    """`[worlds, people, people]`: how much the first cares for the second, from -1 to 1."""
    joy: Tensor
    """How well somebody is loved, from 0 to 1."""
    mood: Tensor
    """For how many ticks it shows that somebody is in love."""
    deeds: Tensor
    """`[worlds, sorts of deeds, people]`: 0 for none, or 1 more than whom it is about."""
    feud: Tensor
    """`[worlds, families, families]`: how much blood is between them, from 0 to 1."""
    feuding: Tensor
    saga: Tensor
    """`[worlds, sorts of sagas, families]`: as in `deeds`, about families."""

    # Kingdoms, `[worlds, kingdoms]`
    hall: Tensor
    """How much is left of each hall, from 1 to 0, or below 0 where there is no kingdom."""
    vacant: Tensor
    """Whether there was no kingdom in the last tick either."""
    seat: Tensor
    """The square of the hall."""
    title: Tensor
    king: Tensor
    """Which of the people rules."""
    house: Tensor
    """Which family does."""
    stock: Tensor
    """`[worlds, kingdoms, 3]`: food, wood and stone."""
    knows: Tensor
    """`[worlds, kingdoms, 6]`: which techniques."""
    insight: Tensor
    """What was studied since the last technique was found."""
    studies: Tensor
    focus: Tensor
    rations: Tensor
    wish: Tensor
    """`[worlds, kingdoms, kingdoms]`: how each would like to stand to each other one."""
    relation: Tensor
    since: Tensor
    """For how many ticks the relation has been the same."""
    news: Tensor
    """`[worlds, sorts of news, kingdoms]`: 0 for none, or 1 more than whom or what it is about."""

    # Animals, `[worlds, animals]`, the deer first
    beast: Tensor
    """How well it is fed, or below 0 if this place is empty."""
    beast_at: Tensor
    beast_born: Tensor
    """How many there have been in this place."""

    # The sky, `[worlds, 6]`
    sky: Tensor
    sky_at: Tensor
    sky_left: Tensor
    sky_size: Tensor


class Land:
    """The size of everything, and helpers for tensors of that size."""

    def __init__(
        self, worlds: int, shape: tuple[int, int], people: int, kingdoms: int, device: torch.device
    ) -> None:
        self.worlds, self.people, self.kingdoms = worlds, people, kingdoms
        self.shape, self.device = shape, device
        self.rows, self.columns = shape
        self.squares = self.rows * self.columns
        self.world = torch.arange(worlds, device=device)
        self.every = self.world[:, None]
        self.spread = torch.arange(self.squares, device=device)
        self.across = (self.spread % self.columns).to(torch.int16)
        self.down = (self.spread // self.columns).to(torch.int16)
        self.slots = torch.arange(people, device=device)
        self.sides = torch.arange(1, kingdoms + 1, device=device)
        self.own = torch.eye(kingdoms, dtype=torch.bool, device=device)

    def map(self, values: Tensor) -> Tensor:
        return values.view(*values.shape[:-1], *self.shape)

    def steps(self, a: Tensor, b: Tensor) -> Tensor:
        """How far two squares are apart, if a step may also be diagonal."""
        across = (a % self.columns - b % self.columns).abs()
        down = torch.div(a, self.columns, rounding_mode="floor")
        down = down - torch.div(b, self.columns, rounding_mode="floor")
        return torch.maximum(across, down.abs())

    def around(self, at: Tensor) -> Tensor:
        """`[..., squares]`: how far it is from each `at` to every square."""
        across = (at % self.columns).to(torch.int16)[..., None] - self.across
        down = torch.div(at, self.columns, rounding_mode="floor").to(torch.int16)
        return torch.maximum(across.abs(), (down[..., None] - self.down).abs())

    def beside(self, at: Tensor) -> Tensor:
        """The four squares around one, or the square itself at the end of the map."""
        x, y = at % self.columns, torch.div(at, self.columns, rounding_mode="floor")
        return torch.stack(
            [
                at - (x > 0).long(),
                at + (x < self.columns - 1).long(),
                at - self.columns * (y > 0).long(),
                at + self.columns * (y < self.rows - 1).long(),
            ],
            -1,
        )

    def next_to(self, squares: Tensor) -> Tensor:
        """Which squares have one of these beside them, or are one."""
        wide = F.pad(self.map(squares), (1, 1, 1, 1))
        beside = wide[:, 1:-1, 1:-1] | wide[:, 1:-1, :-2] | wide[:, 1:-1, 2:]
        return (beside | wide[:, :-2, 1:-1] | wide[:, 2:, 1:-1]).flatten(1)

    def tally(self, s: State) -> Tensor:
        """`[worlds, kingdoms, things]`: how many of each thing each kingdom owns."""
        count = torch.zeros(self.worlds, (self.kingdoms + 1) * THINGS, device=self.device)
        ones = torch.ones((), device=self.device).expand(self.worlds, self.squares)
        count.scatter_add_(1, s.owner * THINGS + s.thing, ones)
        return count.view(self.worlds, -1, THINGS)[:, 1:]

    def sum(self, s: State, values: Tensor) -> Tensor:
        """The sum over the people of each kingdom, `[worlds, kingdoms]`."""
        total = torch.zeros(self.worlds, self.kingdoms, device=self.device)
        return total.scatter_add_(1, s.side - 1, (values * s.alive).float())

    def of(self, s: State, values: Tensor) -> Tensor:
        """For everybody, the value of their kingdom."""
        return values[self.every, s.side - 1]

    def first(self, at: Tensor, wants: Tensor, places: int) -> Tensor:
        """Of all who want something at the same place, one."""
        return first_come(at, wants, places)

    def put(self, s: State, at: Tensor, where: Tensor, what: Tensor) -> None:
        """Change the things on some squares, for at most one of those who are there."""
        change = torch.zeros_like(s.thing).scatter_add_(1, at, (what + 1) * where)
        s.thing = torch.where(change > 0, change - 1, s.thing)

    def at_war(self, s: State) -> Tensor:
        """`[worlds, kingdoms + 1, kingdoms + 1]`, where 0 is nobody."""
        return F.pad(s.relation == WAR, (1, 0, 1, 0))


def soil(ground: Tensor) -> Tensor:
    return (ground >= GRASS) & (ground <= STEPPE)


def dry(ground: Tensor) -> Tensor:
    """Where people can live."""
    return (ground >= BEACH) & (ground < MOUNTAIN)


def building(thing: Tensor) -> Tensor:
    return (thing >= HOUSE) & (thing <= TOWER)


def sites(land: Land, s: State) -> tuple[Tensor, Tensor]:
    """Where something can be built, and where seafarers can do so without owning the land."""
    built = building(s.thing)
    wide = F.max_pool2d(land.map(built)[:, None].float(), 3, 1, 1).flatten(1) > 0
    bare = (s.thing == NOTHING) | (s.thing == STUMP) | (s.thing == RUIN)
    free = (s.ground >= BEACH) & (s.ground <= HILLS) & bare & ~wide
    return free, free & (s.owner == 0) & land.next_to(s.ground <= SEA)


def survey(land: Land, s: State, times: int = 2) -> None:
    """Pass on from square to square how far it is to everything. So people find their way around
    lakes and mountains, and news of what changed travels a few squares per tick."""
    thing, owner = s.thing[:, None], s.owner[:, None]
    mine = owner == land.sides[None, :, None]
    war = land.at_war(s)
    # Buildings of the enemy, and enemies on our own land.
    foreign = war[:, 1:].gather(2, owner.expand(-1, land.kingdoms, -1))
    enters = s.alive & war[land.every, s.owner.gather(1, s.at), s.side]
    entered = torch.zeros_like(s.thing).scatter_add_(1, s.at, enters.long()) > 0
    game = torch.zeros_like(s.thing).scatter_add_(1, s.beast_at, (_deer(s) & (s.beast >= 0)).long())
    free, coast = sites(land, s)
    sails = s.knows[..., SAILING, None] & (s.hall > 0)[..., None]
    goals = torch.cat(
        [
            thing == TREE,
            thing == BUSH,
            (thing == 5) | (thing == 6),
            (game > 0)[:, None],
            mine & building(thing),
            mine & (thing == RIPE),
            (mine & free[:, None]) | (sails & coast[:, None]),
            (building(thing) & foreign) | (mine & entered[:, None]),
        ],
        1,
    )
    high = (s.ground >= MOUNTAIN)[:, None]
    wet = (s.ground <= SEA)[:, None]
    blocked = torch.cat(
        [(high | wet).expand(-1, SHARED, -1), (high | (wet & ~sails)).repeat(1, 4, 1)], 1
    )
    goals, blocked, near = land.map(goals), land.map(blocked), s.near
    for _ in range(times):
        wide = F.pad(near, (1, 1, 1, 1), value=FAR)
        across = torch.minimum(wide[:, :, 1:-1, :-2], wide[:, :, 1:-1, 2:])
        down = torch.minimum(wide[:, :, :-2, 1:-1], wide[:, :, 2:, 1:-1])
        near = (torch.minimum(across, down) + 1).clamp_(max=FAR)
        near = near.masked_fill_(goals, 0).masked_fill_(blocked & ~goals, FAR)
    s.near = near


def _deer(s: State) -> Tensor:
    """Which places are for deer. The others are for wolves."""
    count = s.beast.shape[1]
    return torch.arange(count, device=s.beast.device) < deer_places(count)


def deer_places(animals: int) -> int:
    return animals - animals // 4


CROPS = (PLOWED, GREEN, RIPE)
