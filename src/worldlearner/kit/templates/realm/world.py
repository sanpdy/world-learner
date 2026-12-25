"""An island where kingdoms rise and fall. Seen from above, like an old map that is alive.

This file holds the rules, and pictures.py how everything looks. Both are yours to change:

    make       the settings that can be changed without touching the code
    Realm      what people see, can do and are rewarded for, and what there is to draw
    State      everything that changes
    start      how an island and its first villages come about
    tick       the rules, 4 times a second
    legal      what each person can do at the moment
    see        what a person knows
    settler    people with fixed rules, to compare with
    layers     the map: ground, what stands on it, and who owns it
    draw       where everybody is

People gather berries, wood and stone and bring them home, to the stock of their kingdom. They eat
from it. With wood and stone they build houses, and every house claims the land around it and makes
room for more people. With wood they plow fields, which feed far more people than bushes. What
nobody looks after goes back to nature. Whoever fights beside the people of another kingdom hurts
them, and on their buildings tears them down. A kingdom whose hall falls belongs to the winner, with
its land and its people.

Nobody tells people what to do. All of them share one policy, and each chooses for itself from what
it knows: where to go, and what to do there.

Many islands run at once. Every tensor starts with the dimension `worlds`, and then has the squares
of the map, the places for people or the kingdoms. Write rules for all of them together:
`torch.where(condition, a, b)`, not `if`. Random numbers come from `dice`, never from `torch.rand`,
so that everything can be repeated.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor
from torch.nn import functional as F

from worldlearner.core import Discrete, Field, GroupSpec, Tensors
from worldlearner.kit.ticks import Body, Dice, Happened, TickWorld, best_device
from worldlearner.scene import Kind, Layer, SceneDescription, Tile, Value

from . import pictures

SECOND = 4  # ticks
COLUMNS, ROWS = 96, 60  # squares
SQUARES = COLUMNS * ROWS
FAR = 48.0  # squares: nobody knows of anything beyond

GROUND = (  # name, color and height
    ("deep sea", "#274d7a", -2),
    ("sea", "#356a9c", -1),
    ("beach", "#dcc489", 0),
    ("grass", "#7fa650", 1),
    ("meadow", "#93b558", 1),
    ("forest", "#5f8c48", 1),
    ("steppe", "#c2ac62", 1),
    ("tundra", "#dfe5e6", 1),
    ("hills", "#8b8a72", 2),
    ("mountain", "#77727c", 3),
    ("peak", "#ecebf0", 4),
)
(DEEP, SEA, BEACH, GRASS, MEADOW, FOREST, STEPPE, TUNDRA, HILLS, MOUNTAIN, PEAK) = range(11)

(NOTHING, TREE, STUMP, BUSH, BARE, ROCK, PLOWED, GREEN, RIPE, HOUSE, HALL, RUIN) = range(12)
FOOD, WOOD, STONE = range(3)
LOAD = 3.0  # how much a person carries
MEAL = 1.0  # food from the stock
HUNGER = 1 / 90  # per tick
STORE = 12.0  # how much of each good the hall and every house can keep
TENDED = 1.5  # fields that a person can look after
HOUSE_COSTS = (0.0, 9.0, 3.0)  # food, wood, stone
FIELD_COSTS = 1.0  # wood
ROOM = 5  # people for each house, and for the hall
REACH = 4  # squares: how far around a house the land is claimed
HIT = 0.12  # health per tick, shared by all who are hit
SIEGE = 0.02  # of a hall per tick and person

# What people can do. The first ones say where to go, one square per tick.
PLACES = ("home", "woods", "berries", "rocks", "harvest", "site", "enemy")
WORK = ("gather", "build", "plow", "fight")
OPTIONS = ("rest", *PLACES, "wander", *WORK)
REST, HOME, WOODS, BERRIES, ROCKS, HARVEST, SITE, ENEMY, WANDER, GATHER, BUILD, PLOW, FIGHT = range(
    len(OPTIONS)
)


def make(
    worlds: int,
    kingdoms: int = 4,
    people: int = 240,
    minutes: float = 5.0,
    growth: float = 1.0,
    war: bool = True,
    device: str = "auto",
) -> "Realm":
    """Everything after `worlds` appears as a setting in the Studio.

    At most `people` live on the island at once. `growth` is how fast plants regrow.
    """
    return Realm(worlds, kingdoms, people, minutes, growth, war, device)


@dataclass
class State:
    ground: Tensor
    thing: Tensor
    owner: Tensor
    """For each square, the kingdom counted from 1, or 0 for nobody."""
    near: Tensor
    """`[worlds, maps, rows, columns]`: how many steps it is to the next place of each sort."""

    alive: Tensor
    empty: Tensor
    """Whether nobody was in this place in the last tick either."""
    at: Tensor
    """The square where a person is."""
    side: Tensor
    fed: Tensor
    health: Tensor
    load: Tensor
    """What a person carries, counted from 1, or 0 for nothing."""
    age: Tensor
    lifespan: Tensor

    stock: Tensor
    """`[worlds, kingdoms, 3]`: food, wood and stone."""
    hall: Tensor
    """How much is left of each hall, from 1 to 0, or below 0 for a kingdom that is gone."""


class Realm(TickWorld[State]):
    def __init__(
        self,
        worlds: int,
        kingdoms: int,
        people: int,
        minutes: float,
        growth: float,
        war: bool,
        device: str,
    ) -> None:
        if not 1 <= kingdoms <= len(pictures.KINGDOMS):
            raise ValueError(f"there can be 1 to {len(pictures.KINGDOMS)} kingdoms")
        self.kingdoms, self.people, self.growth, self.war = kingdoms, people, growth, war
        person = GroupSpec(
            slots=people,
            observation={
                "self": Field((6,), meaning="food, health, what I carry (3), whether I am at home"),
                "near": Field((len(PLACES),), low=0, high=1, meaning="how close each place is"),
                "realm": Field(
                    (9,),
                    meaning="food, wood and stone for each of us, how full our houses are, how "
                    "many we are, fields for each of us, our strongest rival's size, the state of "
                    "our hall, and what a house still lacks",
                ),
                "around": Field((2,), low=0, high=1, meaning="friends and enemies beside me"),
                "legal": Field((len(OPTIONS),), low=0, high=1, meaning="what I can do here"),
            },
            action={"do": Discrete(OPTIONS)},
            reward_terms=("brought", "built", "plowed", "children", "fought", "lost", "died"),
        )
        super().__init__(
            worlds,
            {"person": person},
            _scene(kingdoms),
            max_ticks=round(minutes * 60 * SECOND),
            # These worlds are large, so a GPU pays off for a few of them.
            device=best_device(device, 16 * worlds),
            scripted={"settler": self.settler},
        )
        self.world = torch.arange(self.num_worlds, device=self.device)
        self.costs = torch.tensor(HOUSE_COSTS, device=self.device)
        # What is left of a thing after it was gathered.
        after = {TREE: STUMP, BUSH: BARE, ROCK: ROCK, RIPE: PLOWED}
        self.after = torch.tensor([after.get(thing, 0) for thing in range(12)], device=self.device)
        self.enough = torch.tensor([2.0, 1.0, 0.4], device=self.device)
        self.numbers_of_kingdoms = torch.arange(1, kingdoms + 1, device=self.device)

    # How it begins

    def start(self, dice: Dice) -> State:
        height, wet, warm = self._weather(dice)
        ground = _ground(height, wet, warm)
        shape = (self.num_worlds, SQUARES)
        luck = dice.uniform(0, 1, SQUARES)
        woods = _smooth(dice, 10, 16).flatten(1)
        soil = (ground >= GRASS) & (ground <= HILLS)
        thing = torch.zeros(shape, dtype=torch.int64, device=self.device)
        dense = torch.where(ground == FOREST, 0.5, 0.05) + 0.25 * (woods > 0.6)
        dense = torch.where(ground == TUNDRA, 0.12, torch.where(ground == STEPPE, 0.03, dense))
        thing = torch.where(soil & (luck < dense), TREE, thing)
        thing = torch.where(((ground == GRASS) | (ground == MEADOW)) & (luck > 0.95), BUSH, thing)
        thing = torch.where((ground == HILLS) & (luck > 0.7), ROCK, thing)
        thing = torch.where(soil & (luck > 0.55) & (luck < 0.562), ROCK, thing)

        # The first halls, where there is much good land around and no other hall.
        good = ((ground == GRASS) | (ground == MEADOW) | (ground == FOREST)).float()
        value = F.avg_pool2d(self._map(good)[:, None], 11, 1, 5).flatten(1)
        value = value + 0.35 * dice.uniform(0, 1, SQUARES) - 9 * (good == 0)
        hall = torch.zeros_like(thing, dtype=torch.bool)
        homes: list[Tensor] = []
        spread = torch.arange(SQUARES, device=self.device)
        for _ in range(self.kingdoms):
            home = value.argmax(1)
            homes.append(home)
            hall[self.world, home] = True
            far = _steps(home[:, None], spread[None])
            value = value - 4 * (1 - far / 26).clamp(min=0)
        home = torch.stack(homes, 1)  # [worlds, kingdoms]
        owner = torch.zeros_like(thing)
        for number in range(self.kingdoms):
            close = _steps(home[:, number, None], spread[None]) <= REACH + 1
            owner = torch.where(close & (owner == 0) & (ground >= BEACH), number + 1, owner)
        close = _steps(home[:, :, None], spread[None, None]).amin(1) <= 1
        thing = torch.where(hall, HALL, torch.where(close, NOTHING, thing))

        # Islands begin at different moments of their history, so all of it is there to learn.
        places = torch.arange(self.people, device=self.device)
        side = (places % self.kingdoms).expand(self.num_worlds, -1)
        most = self.people // self.kingdoms // 2
        first = 6 + (dice.uniform(0, 1, self.kingdoms) ** 2 * (most - 6)).long()
        alive = places // self.kingdoms < first.gather(1, side)
        begun = first[..., None] / 6
        stock = begun * torch.tensor([10.0, 14.0, 5.0], device=self.device)
        fresh = torch.zeros(self.num_worlds, self.people, device=self.device)
        lifespan = dice.uniform(150, 300, self.people) * SECOND
        s = State(
            ground=ground,
            thing=thing,
            owner=owner,
            near=torch.full(
                (self.num_worlds, 3 + 4 * self.kingdoms, ROWS, COLUMNS), FAR, device=self.device
            ),
            alive=alive,
            empty=~alive,
            at=home.gather(1, side),
            side=side + 1,
            fed=dice.uniform(0.5, 1, self.people),
            health=fresh + 1,
            load=fresh.long(),
            age=(dice.uniform(0, 0.6, self.people) * lifespan).long(),
            lifespan=lifespan.long(),
            stock=stock,
            hall=torch.ones(self.num_worlds, self.kingdoms, device=self.device),
        )
        self._settle(s, first, dice)
        self._survey(s, 16)
        return s

    def _weather(self, dice: Dice) -> tuple[Tensor, Tensor, Tensor]:
        """Maps of how high, wet and warm it is, `[worlds, rows, columns]`."""
        across = torch.linspace(-1, 1, COLUMNS, device=self.device)[None, None]
        along = torch.linspace(-1, 1, ROWS, device=self.device)[None, :, None]
        height = 0.52 * _smooth(dice, 4, 6) + 0.3 * _smooth(dice, 8, 12)
        height = height + 0.13 * _smooth(dice, 15, 24) + 0.05 * _smooth(dice, 30, 48)
        rim = torch.maximum(across.abs(), along.abs())
        height = height + 0.13 - 0.75 * (rim - 0.62).clamp(min=0) / 0.38
        wet = 0.7 * _smooth(dice, 4, 7) + 0.3 * _smooth(dice, 12, 18)
        warm = 0.5 - 0.5 * along + 0.5 * (_smooth(dice, 4, 6) - 0.5)
        return height, wet, warm

    def _settle(self, s: State, people: Tensor, dice: Dice) -> None:
        """Give villages that start larger the houses and fields that they need."""
        for _ in range(8):
            houses = self._owned(s, s.thing == HOUSE)
            lacking = (houses + 1) * ROOM < people
            spot = dice.uniform(0, 1, SQUARES) * self._sites(s)
            best = torch.stack([spot * (s.owner == k) for k in self.numbers_of_kingdoms], 1)
            value, where = best.max(2)
            self._claim(s, where, lacking & (value > 0))
        fields = (s.thing == NOTHING) & self._soil(s) & (s.owner > 0)
        share = (people / 45).clamp(max=0.6)
        share = torch.cat([torch.zeros_like(share[:, :1]), share], 1).gather(1, s.owner)
        chosen = fields & (dice.uniform(0, 1, SQUARES) < share)
        s.thing = torch.where(chosen, PLOWED + dice.whole(3, SQUARES), s.thing)

    # Helpers

    def _map(self, values: Tensor) -> Tensor:
        return values.view(*values.shape[:-1], ROWS, COLUMNS)

    def _owned(self, s: State, squares: Tensor) -> Tensor:
        """How many of these squares each kingdom owns, `[worlds, kingdoms]`."""
        count = torch.zeros(self.num_worlds, self.kingdoms + 1, device=self.device)
        return count.scatter_add_(1, s.owner, squares.float())[:, 1:]

    def _sum(self, s: State, values: Tensor) -> Tensor:
        """The sum over the people of each kingdom, `[worlds, kingdoms]`."""
        total = torch.zeros(self.num_worlds, self.kingdoms, device=self.device)
        return total.scatter_add_(1, s.side - 1, (values * s.alive).float())

    def _soil(self, s: State) -> Tensor:
        return (s.ground >= GRASS) & (s.ground <= STEPPE)

    def _sites(self, s: State) -> Tensor:
        """Where a house can be built, if the land belongs to the builder."""
        built = ((s.thing == HOUSE) | (s.thing == HALL)).float()
        crowded = F.max_pool2d(self._map(built)[:, None], 3, 1, 1).flatten(1) > 0
        dry = (s.ground >= BEACH) & (s.ground <= HILLS)
        return dry & ~crowded & ((s.thing == NOTHING) | (s.thing == STUMP) | (s.thing == RUIN))

    def _claim(self, s: State, where: Tensor, really: Tensor) -> None:
        """Build a house for each kingdom that `really` does, with the free land around it."""
        spread = torch.arange(SQUARES, device=self.device)
        for number in range(self.kingdoms):
            far = _steps(where[:, number, None], spread[None])
            mine = really[:, number, None]
            s.thing = torch.where(mine & (far == 0), HOUSE, s.thing)
            free = (s.owner == 0) & (s.ground >= BEACH)
            s.owner = torch.where(mine & free & (far <= REACH), number + 1, s.owner)

    def _survey(self, s: State, times: int = 2) -> None:
        """Pass on from square to square how far it is to everything. So people find their way
        around lakes and mountains, and news of what changed travels a few squares per tick."""
        kingdom = self.numbers_of_kingdoms[None, :, None]
        thing, owner = s.thing[:, None], s.owner[:, None]
        mine = owner == kingdom
        built = (thing == HOUSE) | (thing == HALL)
        enemies = torch.zeros(
            self.num_worlds, self.kingdoms + 1, SQUARES, dtype=torch.bool, device=self.device
        )
        who, slot = s.alive.nonzero(as_tuple=True)
        enemies[who, s.side[who, slot], s.at[who, slot]] = True
        # An enemy is a building of theirs, or one of them on our land.
        count = enemies[:, 1:].long().sum(1, keepdim=True)
        intruder = (count - enemies[:, 1:].long() > 0) & mine
        goals = torch.cat(
            [
                thing == TREE,
                thing == BUSH,
                thing == ROCK,
                mine & built,
                mine & (thing == RIPE),
                mine & self._sites(s)[:, None],
                (built & (owner > 0) & ~mine) | intruder,
            ],
            1,
        )
        goals = self._map(goals)
        blocked = self._map(_blocked(s.ground))[:, None]
        near = s.near
        for _ in range(times):
            wide = F.pad(near, (1, 1, 1, 1), value=FAR)
            beside = torch.minimum(
                torch.minimum(wide[:, :, 1:-1, :-2], wide[:, :, 1:-1, 2:]),
                torch.minimum(wide[:, :, :-2, 1:-1], wide[:, :, 2:, 1:-1]),
            )
            near = (beside + 1).clamp(max=FAR).masked_fill(goals, 0).masked_fill(blocked, FAR)
        s.near = near

    def _distances(self, s: State, at: Tensor) -> Tensor:
        """`[worlds, people, places]`: how far it is from a square to each of PLACES."""
        near = s.near.flatten(2)
        k, side = self.kingdoms, s.side - 1
        which = torch.stack(
            [
                3 + side,
                *(torch.full_like(side, shared) for shared in range(3)),
                *(3 + part * k + side for part in (1, 2, 3)),
            ],
            2,
        )
        return near[self.world[:, None, None], which, at[..., None]]

    # The rules

    def tick(self, s: State, act: Mapping[str, Tensors], dice: Dice) -> Happened:
        do = act["person"]["do"].where(s.alive, REST)
        world = self.world[:, None]
        before, stock = s.at, s.stock
        s.empty = ~s.alive

        # Walking: to a neighbour that is nearer to the goal, or anywhere.
        steps = _beside(s.at)  # [worlds, people, 4]
        blocked = _blocked(s.ground)[world[..., None], steps] | (steps == s.at[..., None])
        far = torch.stack([self._distances(s, steps[..., i]) for i in range(4)], 2)
        goal = (do - HOME).clamp(0, len(PLACES) - 1)
        far = far.gather(3, goal[..., None, None].expand(-1, -1, 4, 1))[..., 0]
        far = torch.where((do == WANDER)[..., None], 0, far)
        luck = dice.uniform(0, 0.9, self.people, 4)
        chosen = (far + luck + 1000 * blocked).argmin(2, keepdim=True)
        walks = (do >= HOME) & (do <= WANDER) & ~blocked.gather(2, chosen)[..., 0]
        s.at = torch.where(walks, steps.gather(2, chosen)[..., 0], s.at)
        s.at = s.at.where(s.alive, before)

        # Gathering. If two want the same thing, one of them gets it.
        under = s.thing.gather(1, s.at)
        takes = self._first(s.at, do == GATHER)
        found = torch.where(under == TREE, WOOD, torch.where(under == ROCK, STONE, FOOD)) + 1
        s.load = torch.where(takes, found, s.load)
        used = (under == ROCK) & (dice.uniform(0, 1, self.people) < 0.04)
        left = torch.where(used, NOTHING, self.after[under])
        self._put(s, s.at, takes, left)

        # Whoever comes home hands over what they carry.
        home = self._distances(s, s.at)[..., 0] <= 1
        gives = s.alive & home & (s.load > 0) & (do != GATHER)
        brought = F.one_hot(s.load, 4)[..., 1:] * LOAD * gives[..., None]
        size = self._sum(s, s.alive).clamp(min=1)
        houses = self._owned(s, s.thing == HOUSE)
        fields = self._owned(s, (s.thing >= PLOWED) & (s.thing <= RIPE))
        crowded, short = size > 0.7 * ROOM * (houses + 1), fields < TENDED * size
        # The less there is, the more it is worth. Wood and stone only if there is a use for them,
        # or people would waste them so that bringing more pays again.
        needs = [torch.ones_like(crowded), crowded | short, crowded]
        use = 0.1 + 0.9 * torch.stack(needs, 2).float()
        worth = use / (1 + stock / (size[..., None] * self.enough))
        paid = (brought / LOAD * worth[world, s.side - 1]).sum(2)
        gained = torch.stack([self._sum(s, brought[..., i]) for i in range(3)], 2)
        s.stock = torch.minimum(s.stock + gained, STORE * (houses + 1)[..., None])
        s.load = s.load.masked_fill(gives, 0)

        # Building and plowing, one of each per kingdom and tick. It pays if it was needed.
        needed, useful = crowded.gather(1, s.side - 1), short.gather(1, s.side - 1)
        builds = self._chosen(s, do == BUILD)
        plows = self._chosen(s, do == PLOW)
        spot = self._where(s, builds)
        self._claim(s, spot, builds.any(1)[:, None] & (self._sum(s, builds) > 0))
        self._put(s, s.at, plows, torch.full_like(under, PLOWED))
        s.stock = s.stock - self._sum(s, builds)[..., None] * self.costs
        s.stock[..., WOOD] -= self._sum(s, plows) * FIELD_COSTS
        s.stock = s.stock.clamp(min=0)  # both may have counted on the same wood

        # War.
        fights = s.alive & (do == FIGHT)
        dealt, hurt = self._fight(s, fights)
        lost = self._siege(s, fights & (dealt == 0), dice)

        # Eating.
        s.fed = s.fed - HUNGER
        hungry = s.alive & (s.fed < 0.5)
        asks = self._sum(s, hungry & (s.owner.gather(1, s.at) == s.side))
        served = (s.stock[..., FOOD] / (asks * MEAL).clamp(min=1e-6)).clamp(max=1)
        luck = dice.uniform(0, 1, self.people)
        eats = hungry & (s.owner.gather(1, s.at) == s.side)
        eats = eats & (luck < served.gather(1, s.side - 1))
        s.stock[..., FOOD] = (s.stock[..., FOOD] - self._sum(s, eats) * MEAL).clamp(min=0)
        snack = hungry & ~eats & (s.load == FOOD + 1) & (s.fed < 0.25)
        s.load = s.load.masked_fill(snack, 0)
        s.fed = (s.fed + 0.5 * (eats | snack)).clamp(0, 1)
        s.health = (s.health + torch.where(s.fed > 0, 0.01, -0.03) - hurt).clamp(max=1)

        # Death, of hunger, in war or of age.
        s.age = s.age + 1
        killed = s.alive & (s.health <= 0)
        old = s.alive & (s.age > s.lifespan)
        s.alive = s.alive & ~killed & ~old
        born = self._birth(s, dice)
        self._neglect(s, fields / size, ROOM * houses / size, dice)
        self._grow(s, dice)
        self._survey(s)

        remain = (self._sum(s, s.alive) > 0) & (s.hall > 0)
        s.hall = torch.where(self._sum(s, s.alive) > 0, s.hall, -1.0)
        over = remain.sum(1) < min(2, self.kingdoms)
        return Happened(
            reward={
                "person": {
                    "brought": paid,
                    "built": 2.0 * (builds & needed),
                    "plowed": 0.4 * (plows & useful),
                    # Everybody is glad of every child, and the more so the fewer they are.
                    "children": 2.0 * (born / size).gather(1, s.side - 1),
                    "fought": 2.0 * dealt,
                    "lost": -2.0 * lost,
                    "died": -1.0 * killed,
                }
            },
            over=over,
            events={"person": {"built": builds, "killed": killed}},
        )

    def _first(self, at: Tensor, wants: Tensor) -> Tensor:
        """Of all people who want something on the same square, one."""
        slot = torch.arange(self.people, device=self.device).expand_as(at)
        best = torch.full((self.num_worlds, SQUARES), self.people, device=self.device)
        best = best.scatter_reduce(1, at, slot.where(wants, self.people), "amin")
        return wants & (best.gather(1, at) == slot)

    def _chosen(self, s: State, wants: Tensor) -> Tensor:
        """Of all people of a kingdom who want something, one."""
        slot = torch.arange(self.people, device=self.device).expand_as(s.at)
        best = torch.full((self.num_worlds, self.kingdoms), self.people, device=self.device)
        best = best.scatter_reduce(1, s.side - 1, slot.where(wants, self.people), "amin")
        return wants & (best.gather(1, s.side - 1) == slot)

    def _where(self, s: State, chosen: Tensor) -> Tensor:
        """The square of the one person that was chosen in each kingdom."""
        where = torch.zeros(self.num_worlds, self.kingdoms, dtype=torch.int64, device=self.device)
        return where.scatter_add_(1, s.side - 1, s.at * chosen)

    def _put(self, s: State, at: Tensor, where: Tensor, what: Tensor) -> None:
        """Change the things on some squares, at most one person for each."""
        change = torch.zeros_like(s.thing).scatter_add_(1, at, (what + 1) * where)
        s.thing = torch.where(change > 0, change - 1, s.thing)

    def _fight(self, s: State, fights: Tensor) -> tuple[Tensor, Tensor]:
        """How much each person hurt others, and was hurt."""
        if not self.war:
            return torch.zeros_like(s.fed), torch.zeros_like(s.fed)
        reach = _steps(s.at[:, :, None], s.at[:, None]) <= 1
        foes = reach & (s.side[:, :, None] != s.side[:, None]) & s.alive[:, None]
        hits = foes & fights[:, :, None]
        each = HIT / hits.sum(2).clamp(min=1)
        return HIT * hits.any(2), (hits * each[..., None]).sum(1)

    def _siege(self, s: State, free: Tensor, dice: Dice) -> Tensor:
        """Tear down the buildings of others. Returns whose kingdom has fallen."""
        lost = torch.zeros_like(s.alive)
        if not self.war:
            return lost
        whose, under = s.owner.gather(1, s.at), s.thing.gather(1, s.at)
        there = free & (whose > 0) & (whose != s.side)
        burns = there & (under == HOUSE) & (dice.uniform(0, 1, self.people) < 0.12)
        self._put(s, s.at, self._first(s.at, burns), torch.full_like(under, RUIN))
        at_hall = there & (under == HALL)
        force = torch.zeros(self.num_worlds, (self.kingdoms + 1) ** 2, device=self.device)
        pair = whose * (self.kingdoms + 1) + s.side
        force = force.scatter_add_(1, pair, at_hall.float())
        force = force.view(-1, self.kingdoms + 1, self.kingdoms + 1)[:, 1:, 1:]
        s.hall = torch.where(
            s.hall > 0, (s.hall + 0.004).clamp(max=1) - SIEGE * force.sum(2), s.hall
        )
        fallen = (s.hall <= 0) & (force.sum(2) > 0)
        if not fallen.any():
            return lost
        # Its land and its people go to whoever brought the most. Only one falls in a tick.
        fallen = fallen & (fallen.cumsum(1) == 1)
        winner = force.argmax(2) + 1  # [worlds, kingdoms]
        zero = torch.zeros_like(winner[:, :1])
        become = torch.where(fallen, winner, self.numbers_of_kingdoms)
        become = torch.cat([zero, become], 1)
        lost = s.alive & fallen.gather(1, s.side - 1)
        gone = torch.cat([zero.bool(), fallen], 1).gather(1, s.owner)
        s.thing = torch.where(gone & (s.thing == HALL), HOUSE, s.thing)
        spoils = torch.zeros_like(s.stock)
        spoils = spoils.scatter_add_(
            1, (winner - 1)[..., None].expand(-1, -1, 3), s.stock * fallen[..., None]
        )
        s.stock = s.stock.masked_fill(fallen[..., None], 0) + spoils
        s.owner, s.side = become.gather(1, s.owner), become.gather(1, s.side)
        s.hall = s.hall.masked_fill(fallen, -1)
        return lost

    def _birth(self, s: State, dice: Dice) -> Tensor:
        """A child for each kingdom that has room and food for one, beside one of its people.

        Returns how many were born in each.
        """
        size, houses = self._sum(s, s.alive), self._owned(s, s.thing == HOUSE)
        plenty = s.stock[..., FOOD] > 3 + 0.3 * size
        born = plenty & (size > 0) & (size < (houses + 1) * ROOM)
        born = born & (dice.uniform(0, 1, self.kingdoms) < 0.012 * size.clamp(max=20))
        # The first free place goes to the first kingdom with a child, and so on.
        free = ~s.alive & s.empty
        place = torch.where(free, free.cumsum(1), 0)
        order = torch.where(born, born.cumsum(1), -1)
        match = place[:, :, None] == order[:, None]
        new = match.any(2)
        side = match.long().argmax(2) + 1
        # Where one of them is, and all are as likely.
        luck = dice.uniform(0, 1, self.people) * s.alive
        ours = s.side[:, None] == self.numbers_of_kingdoms[None, :, None]
        parent = (luck[:, None] * ours).argmax(2)
        s.at = torch.where(new, s.at.gather(1, parent.gather(1, side - 1)), s.at)
        s.side = torch.where(new, side, s.side)
        s.fed, s.health = torch.where(new, 0.8, s.fed), torch.where(new, 1.0, s.health)
        s.load, s.age = s.load.masked_fill(new, 0), s.age.masked_fill(new, 0)
        lifespan = (dice.uniform(150, 300, self.people) * SECOND).long()
        s.lifespan = torch.where(new, lifespan, s.lifespan)
        s.alive = s.alive | new
        born_to = torch.zeros_like(size).scatter_add_(1, side - 1, new.float())
        s.stock[..., FOOD] = (s.stock[..., FOOD] - 2 * born_to).clamp(min=0)
        return born_to

    def _neglect(self, s: State, fields: Tensor, room: Tensor, dice: Dice) -> None:
        """Nature takes back the fields and houses of which a kingdom has too many."""
        luck = dice.uniform(0, 1, SQUARES)
        zero = torch.zeros_like(fields[:, :1])
        wild = torch.cat([zero + 9, fields / TENDED], 1).gather(1, s.owner) > 1.3
        empty = torch.cat([zero + 9, room], 1).gather(1, s.owner) > 2.2
        crops = (s.thing >= PLOWED) & (s.thing <= RIPE)
        s.thing = torch.where(crops & wild & (luck < 0.01), NOTHING, s.thing)
        s.thing = torch.where((s.thing == HOUSE) & empty & (luck < 0.004), RUIN, s.thing)

    def _grow(self, s: State, dice: Dice) -> None:
        luck, t = dice.uniform(0, 1, SQUARES), s.thing
        for old, new, pace in (
            (STUMP, TREE, 0.02),
            (BARE, BUSH, 0.006),
            (PLOWED, GREEN, 0.02),
            (GREEN, RIPE, 0.02),
            (RUIN, NOTHING, 0.01),
        ):
            t = torch.where((s.thing == old) & (luck < pace * self.growth), new, t)
        # Forests come back on land that nobody uses.
        wild = (s.ground == FOREST) & (s.owner == 0) & (s.thing == NOTHING)
        s.thing = torch.where(wild & (luck < 0.002 * self.growth), STUMP, t)

    # What people know and can do

    def present(self, s: State) -> Mapping[str, Tensor]:
        return {"person": s.alive}

    def legal(self, s: State) -> Mapping[str, Tensors]:
        return {"person": {"do": self._legal(s)}}

    def _legal(self, s: State) -> Tensor:
        far = self._distances(s, s.at)
        goes = (far > 0) & (far < FAR)
        under, whose = s.thing.gather(1, s.at), s.owner.gather(1, s.at)
        stock = s.stock[self.world[:, None], s.side - 1]
        ours, idle = whose == s.side, s.load == 0
        grown = (under == TREE) | (under == BUSH) | (under == ROCK) | ((under == RIPE) & ours)
        site = ours & self._sites(s).gather(1, s.at) & (stock >= self.costs).all(2)
        soil = self._soil(s).gather(1, s.at) & ((under == NOTHING) | (under == STUMP))
        field = ours & soil & (stock[..., WOOD] >= FIELD_COSTS)
        around = self._around(s)
        building = (whose > 0) & ~ours & ((under == HOUSE) | (under == HALL))
        fight = self.war & ((around[..., 1] > 0) | building)
        always = torch.ones_like(ours)
        goes = torch.cat([goes[..., :6], goes[..., 6:] & self.war], 2)
        return torch.stack([always, *goes.unbind(2), always, grown & idle, site, field, fight], 2)

    def _around(self, s: State) -> Tensor:
        """How many friends and enemies are beside each person."""
        close = (_steps(s.at[:, :, None], s.at[:, None]) <= 1) & s.alive[:, None]
        same = s.side[:, :, None] == s.side[:, None]
        return torch.stack([(close & same).sum(2) - 1, (close & ~same).sum(2)], 2).clamp(min=0)

    def _realm(self, s: State) -> Tensor:
        """`[worlds, kingdoms, 9]`: how each kingdom is doing."""
        size = self._sum(s, s.alive)
        some = size.clamp(min=1)
        houses = self._owned(s, s.thing == HOUSE)
        fields = self._owned(s, (s.thing >= PLOWED) & (s.thing <= RIPE))
        rivals = size[:, None].expand(-1, self.kingdoms, -1)
        own = torch.eye(self.kingdoms, dtype=torch.bool, device=self.device)
        rival = rivals.masked_fill(own, 0).amax(2)
        lacks = (self.costs - s.stock).clamp(min=0).sum(2) / sum(HOUSE_COSTS)
        return torch.cat(
            [
                (s.stock / some[..., None] / 4).clamp(max=1),
                torch.stack(
                    [
                        (size / ((houses + 1) * ROOM)).clamp(max=1.5) / 1.5,
                        size / self.people,
                        (fields / some / 2).clamp(max=1),
                        (rival / some / 2).clamp(max=1),
                        s.hall.clamp(0, 1),
                        lacks,
                    ],
                    2,
                ),
            ],
            2,
        )

    def see(self, s: State) -> Mapping[str, Tensors]:
        far = self._distances(s, s.at)
        own = torch.cat(
            [
                s.fed[..., None],
                s.health[..., None].clamp(0, 1),
                F.one_hot(s.load, 4)[..., 1:].float(),
                (s.owner.gather(1, s.at) == s.side)[..., None].float(),
            ],
            2,
        )
        return {
            "person": {
                "self": own,
                "near": (1 - far / FAR) ** 2,
                "realm": self._realm(s)[self.world[:, None], s.side - 1],
                "around": (self._around(s) / 6).clamp(max=1).float(),
                "legal": self._legal(s).float(),
            }
        }

    def settler(self, s: State, dice: Dice) -> Mapping[str, Tensors]:
        """Sensible people: they do what their kingdom lacks most, and fight when they are more."""
        can = self._legal(s)
        realm = self._realm(s)[self.world[:, None], s.side - 1]
        food, wood, stone, full, size, fields, rival, _, _ = realm.unbind(2)
        slot = torch.arange(self.people, device=self.device)
        do = torch.full_like(s.at, WANDER)

        def prefer(option: int, when: Tensor) -> None:
            nonlocal do
            do = torch.where(when & can[..., option], option, do)

        everybody = torch.ones_like(can[..., 0])
        war = (rival < 0.42) & (size > 0.12) & (slot % 3 != 0)
        # From the least to the most important.
        prefer(HOME, everybody)
        prefer(WANDER, slot % 4 != 0)
        prefer(WOODS, wood < 0.5)
        prefer(ENEMY, war)
        prefer(ROCKS, (stone < 0.1) & (slot % 3 == 0))
        prefer(WOODS, (wood < 0.3) & (slot % 3 == 1))
        prefer(BERRIES, food < 0.3)
        prefer(HARVEST, (food < 0.8) & (slot % 3 != 1))
        prefer(PLOW, (fields < 0.6) & (slot % 2 == 0))
        prefer(SITE, (full > 0.5) & (slot % 8 == 0))
        prefer(GATHER, do != WANDER)
        prefer(BUILD, full > 0.5)
        prefer(HOME, s.load > 0)
        prefer(HOME, s.fed < 0.35)
        prefer(FIGHT, everybody)
        return {"person": {"do": do}}

    # What there is to draw

    def layers(self, s: State, world: int) -> Sequence[Tensor]:
        return [self._map(part[world]) for part in (s.ground, s.thing, s.owner)]

    def draw(self, s: State, world: int) -> Sequence[Body]:
        slots = cast("list[int]", s.alive[world].nonzero()[:, 0].tolist())
        rows = cast("list[list[int]]", torch.stack([s.at[world], s.side[world]], 1).tolist())
        bodies: list[Body] = []
        for slot in slots:
            at, side = rows[slot]
            # Not all in the middle of a square, so that a crowd looks like one.
            x = at % COLUMNS + 0.25 + 0.5 * (slot * 7 % 11) / 10
            y = at // COLUMNS + 0.1 + 0.6 * (slot * 5 % 13) / 12
            bodies.append(Body("person", slot, x=x, y=y, z=0, values=(side,)))
        return bodies

    def numbers(self, s: State, world: int) -> Sequence[float]:
        return cast("list[float]", self._sum(s, s.alive)[world].tolist())


def _smooth(dice: Dice, rows: int, columns: int) -> Tensor:
    """Hills and valleys from 0 to 1, `[worlds, ROWS, COLUMNS]`. More rows make them smaller."""
    coarse = dice.uniform(0, 1, rows, columns)[:, None]
    return F.interpolate(coarse, (ROWS, COLUMNS), mode="bicubic", align_corners=True)[:, 0]


def _ground(height: Tensor, wet: Tensor, warm: Tensor) -> Tensor:
    ground = torch.full_like(height, GRASS, dtype=torch.int64)
    ground = torch.where(wet > 0.48, MEADOW, ground)
    ground = torch.where(wet > 0.58, FOREST, ground)
    ground = torch.where((warm > 0.72) & (wet < 0.55), STEPPE, ground)
    ground = torch.where(warm < 0.2, TUNDRA, ground)
    for low, what in ((0.71, HILLS), (0.78, MOUNTAIN), (0.86, PEAK)):
        ground = torch.where(height > low, what, ground)
    for high, what in ((0.44, BEACH), (0.41, SEA), (0.3, DEEP)):
        ground = torch.where(height < high, what, ground)
    return ground.flatten(1)


def _blocked(ground: Tensor) -> Tensor:
    return (ground <= SEA) | (ground >= MOUNTAIN)


def _steps(a: Tensor, b: Tensor) -> Tensor:
    """How far two squares are apart, if a step may also be diagonal."""
    across = (a % COLUMNS - b % COLUMNS).abs()
    return torch.maximum(across, (a // COLUMNS - b // COLUMNS).abs())


def _beside(at: Tensor) -> Tensor:
    """The four squares around one, or the square itself at the end of the map."""
    x, y = at % COLUMNS, at // COLUMNS
    return torch.stack(
        [
            at - (x > 0).long(),
            at + (x < COLUMNS - 1).long(),
            at - COLUMNS * (y > 0).long(),
            at + COLUMNS * (y < ROWS - 1).long(),
        ],
        -1,
    )


def _scene(kingdoms: int) -> SceneDescription:
    p = pictures
    things = {
        TREE: ("tree", p.TREES),
        STUMP: ("sapling", p.SAPLING),
        BUSH: ("berries", p.BUSH),
        BARE: ("bush", p.BARE),
        ROCK: ("rock", p.ROCK),
        PLOWED: ("field", p.FIELD[:1]),
        GREEN: ("young wheat", p.FIELD[1:2]),
        RIPE: ("ripe wheat", p.FIELD[2:]),
        HOUSE: ("house", p.HOUSE),
        HALL: ("hall", p.HALL),
        RUIN: ("ruin", p.RUIN),
    }
    tiles = [Tile("nothing")] + [Tile(name, pictures=drawn) for name, drawn in things.values()]
    lands = [Tile("nobody"), *(Tile(f"kingdom {i + 1}", p.KINGDOMS[i]) for i in range(kingdoms))]
    return SceneDescription(
        dimensions=3,
        seconds_per_tick=1 / SECOND,
        low=(0, 0, 0),
        high=(COLUMNS, ROWS, 1),
        kinds=(
            Kind("person", (), (Value("kingdom", 0, kingdoms),), None, p.PERSON, side="kingdom"),
        ),
        numbers=tuple(Value(f"kingdom_{i + 1}", 0, 200) for i in range(kingdoms)),
        seen_from="above",
        layers=(
            Layer("ground", COLUMNS, ROWS, tuple(Tile(*ground) for ground in GROUND)),
            Layer("things", COLUMNS, ROWS, tuple(tiles), "things"),
            Layer("land", COLUMNS, ROWS, tuple(lands), "areas"),
        ),
        colors=p.COLORS,
    )
