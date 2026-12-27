"""What you can do to the island while you watch it live. Add your own at the end."""

from collections.abc import Callable
from typing import cast

import torch
from torch import Tensor

from worldlearner.core import Power
from worldlearner.kit.ticks import Dice, Spot

from . import ties, words
from .maps import (
    BEACH,
    BUSH,
    DEEP,
    FOREST,
    GRASS,
    GREEN,
    HILLS,
    MEADOW,
    MOUNTAIN,
    NOTHING,
    ORE,
    PEAK,
    PLOWED,
    RIPE,
    ROCK,
    SEA,
    TREE,
)
from .nature import ILL, appear, breed, ignite, strike
from .pictures import ICONS
from .politics import found, price, relate
from .state import (
    CLOUD,
    GROWN,
    KNOWLEDGE,
    METEOR,
    PEACE,
    SECOND,
    WAR,
    Land,
    State,
    building,
    deer_places,
    dry,
    soil,
)

type Act = Callable[[Land, State, Spot, Dice], None]
_LADDER = (DEEP, SEA, BEACH, GRASS, HILLS, MOUNTAIN, PEAK)


def powers(land: Land) -> dict[Power, Callable[[State, Spot, Dice], None]]:
    def bound(act: Act) -> Callable[[State, Spot, Dice], None]:
        return lambda s, spot, dice: act(land, s, spot, dice)

    return {
        Power(name, about, group, brush, ICONS[name if name in ICONS else "law"]): bound(act)
        for name, about, group, brush, act in _ALL
    }


def _where(land: Land, s: State, spot: Spot) -> tuple[Tensor, Tensor, Tensor]:
    """The square in the middle, the squares under the brush, and in which world."""
    x = min(max(int(spot.x), 0), land.columns - 1)
    y = min(max(int(spot.y), 0), land.rows - 1)
    across = land.spread % land.columns - x
    down = torch.div(land.spread, land.columns, rounding_mode="floor") - y
    here = land.world == spot.world
    under = (across**2 + down**2 <= max(spot.size, 0.5) ** 2) & here[:, None]
    return torch.full_like(land.world, y * land.columns + x), under, here


def _people(s: State, under: Tensor) -> Tensor:
    return s.alive & under.gather(1, s.at)


def _shape(s: State, under: Tensor, step: int) -> None:
    ladder = torch.tensor(_LADDER, device=s.ground.device)
    level = torch.zeros(PEAK + 1, dtype=torch.int64, device=s.ground.device)
    for ground in range(PEAK + 1):
        close = GRASS if GRASS <= ground < HILLS else ground
        level[ground] = _LADDER.index(close)
    new = ladder[(level[s.ground] + step).clamp(0, len(_LADDER) - 1)]
    s.ground = torch.where(under, new, s.ground)
    bare = under & ((new < BEACH) | (new >= MOUNTAIN))
    s.thing = s.thing.masked_fill(bare, NOTHING)
    s.owner = s.owner.masked_fill(bare, 0)
    s.fire = s.fire.masked_fill(bare, 0)


def _raise(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    _shape(s, _where(land, s, spot)[1], 1)


def _lower(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    _shape(s, _where(land, s, spot)[1], -1)


def _plant(
    land: Land, s: State, spot: Spot, dice: Dice, ground: int, things: tuple[int, ...], share: float
) -> None:
    under = _where(land, s, spot)[1] & dry(s.ground) & ~building(s.thing)
    luck = dice.uniform(0, 1, land.squares)
    kinds = torch.tensor(things, device=land.device)[dice.whole(len(things), land.squares)]
    s.ground = torch.where(under, ground, s.ground)
    s.thing = torch.where(under, torch.where(luck < share, kinds, NOTHING), s.thing)


def _forest(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    _plant(land, s, spot, dice, FOREST, (TREE,), 0.7)


def _meadow(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    _plant(land, s, spot, dice, MEADOW, (BUSH,), 0.3)


def _rocks(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    _plant(land, s, spot, dice, HILLS, (ROCK, ORE), 0.5)


def _settle(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    """Eight people. On land that belongs to somebody they join in, and elsewhere they begin
    a kingdom, as long as there is room for another one."""
    middle, _, here = _where(land, s, spot)
    free = ~s.alive & s.empty & here[:, None]
    new = free & (free.cumsum(1) <= 8) & dry(s.ground.gather(1, middle[:, None]))
    really = new.any(1)
    whose = s.owner.gather(1, middle[:, None])
    begins = really & (whose[:, 0] == 0)
    room = ((s.hall <= 0) & s.vacant).any(1)
    new = new & (~begins | room)[:, None]
    s.side = torch.where(new, whose.clamp(min=1), s.side)
    s.at = torch.where(new, middle[:, None], s.at)
    s.alive = s.alive | new
    s.fed, s.health = s.fed.masked_fill(new, 0.9), s.health.masked_fill(new, 1.0)
    s.load, s.sick = s.load.masked_fill(new, 0), s.sick.masked_fill(new, 0)
    s.age = torch.where(new, 200 + dice.whole(200, land.people), s.age)
    s.lifespan = torch.where(new, 800 + dice.whole(400, land.people), s.lifespan)
    s.name = torch.where(new, dice.whole(len(words.NAMES), land.people), s.name)
    s.folk = torch.where(new, dice.whole(len(words.FOLKS), 1), s.folk)
    s.gifts = torch.where(new[..., None], dice.uniform(0.2, 0.9, land.people, 5), s.gifts)
    s.skills = torch.where(new[..., None], dice.uniform(0.1, 0.4, land.people, 4), s.skills)
    s.loyalty = s.loyalty.masked_fill(new, 0.8)
    # Two families, of names that nobody has at the moment.
    free = (ties.members(land, s) == 0) * dice.uniform(0.1, 1, ties.FAMILIES)
    two = free.topk(2, 1).indices[:, land.slots % 2]
    s.family = torch.where(new, two, s.family)
    s.spouse, s.mood = s.spouse.masked_fill(new, -1), s.mood.masked_fill(new, 0)
    s.parents = s.parents.masked_fill(new[..., None], -1)
    s.bond = torch.where(new[:, :, None] & new[:, None], 0.4, s.bond)
    title = dice.whole(len(words.TITLES), 1)
    found(land, s, begins & room, middle, new.long().argmax(1), new, None, title)


def _animals(land: Land, s: State, spot: Spot, deer: bool) -> None:
    middle, _, here = _where(land, s, spot)
    count = s.beast.shape[1]
    sort = (torch.arange(count, device=land.device) < deer_places(count)) == deer
    for _ in range(4):
        place = (s.beast < 0) & sort
        breed(s, place.long().argmax(1), place.any(1) & here, middle, 1.0)


def _deer(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    _animals(land, s, spot, True)


def _wolves(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    _animals(land, s, spot, False)


def _bless(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    """Everybody is well, fed, loyal and lives longer."""
    who = _people(s, _where(land, s, spot)[1])
    s.health, s.fed = s.health.masked_fill(who, 1), s.fed.masked_fill(who, 1)
    s.sick, s.loyalty = s.sick.masked_fill(who, -5 * ILL), s.loyalty.masked_fill(who, 1)
    s.lifespan = s.lifespan + 160 * who


def _harvest(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    under = _where(land, s, spot)[1]
    crops = (s.thing == PLOWED) | (s.thing == GREEN)
    s.thing = torch.where(under & crops, RIPE, s.thing)
    empty = under & soil(s.ground) & (s.thing == NOTHING) & (s.owner == 0)
    s.thing = torch.where(empty & (dice.uniform(0, 1, land.squares) < 0.3), BUSH, s.thing)


def _teach(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    """People know more, and their kingdom finds its next technique."""
    who = _people(s, _where(land, s, spot)[1])
    s.skills = s.skills.clone()
    better = s.skills[..., KNOWLEDGE] + 0.4 * (1 - s.skills[..., KNOWLEDGE])
    s.skills[..., KNOWLEDGE] = torch.where(who, better, s.skills[..., KNOWLEDGE])
    s.insight = torch.where(land.sum(s, who) > 0, price(s), s.insight)


def _rain(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    middle, _, here = _where(land, s, spot)
    size = torch.full_like(middle, max(2, round(spot.size)))
    appear(s, CLOUD, middle, here, size, 10 * SECOND)


def _lightning(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    middle, _, here = _where(land, s, spot)
    strike(s, middle, here)
    hit = s.alive & here[:, None] & (land.steps(s.at, middle[:, None]) <= 1)
    s.health = s.health - 0.7 * hit


def _fire(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    ignite(s, _where(land, s, spot)[1])


def _meteor(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    middle, _, here = _where(land, s, spot)
    appear(s, METEOR, middle, here, torch.full_like(middle, max(1, round(spot.size))), 6)


def _plague(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    s.sick = torch.where(_people(s, _where(land, s, spot)[1]), ILL, s.sick)


def _revolt(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    """The people here break away from their kingdom, if they are not at its hall."""
    middle, under, here = _where(land, s, spot)
    whose = s.owner.gather(1, middle[:, None])[:, 0]
    parent = (whose - 1).clamp(min=0)
    who = _people(s, under) & (s.side == whose[:, None])
    seat = s.seat.gather(1, parent[:, None])[:, 0]
    really = here & (whose > 0) & who.any(1) & (land.steps(seat, middle) > 4)
    title = dice.whole(len(words.TITLES), 1)
    number, really = found(land, s, really, middle, who.long().argmax(1), who, parent, title)
    about = torch.zeros_like(s.news[:, 0]).scatter_(1, number[:, None], parent[:, None] + 1)
    s.news[:, words.REVOLT] += about * really[:, None]


def _peace(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    """Every kingdom under the brush makes peace with everybody."""
    whose = _touched(land, s, _where(land, s, spot)[1])
    pair = whose[:, None] | whose[..., None]
    relate(land, s, s.relation.masked_fill(pair & (s.relation == WAR), PEACE))
    s.wish = s.wish.masked_fill(pair, PEACE)


def _war(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    """The kingdoms under the brush fight each other. One alone attacks its nearest neighbour."""
    whose = _touched(land, s, _where(land, s, spot)[1])
    far = land.steps(s.seat[:, :, None], s.seat[:, None]) + 999 * (s.hall <= 0)[:, None]
    nearest = (far + 9999 * land.own).argmin(2, keepdim=True)
    alone = (whose.sum(1) == 1)[:, None, None]
    foe = torch.zeros_like(s.relation, dtype=torch.bool).scatter_(2, nearest, True)
    pair = whose[..., None] & torch.where(alone, foe, whose[:, None]) & ~land.own
    relate(land, s, torch.where(pair | pair.mT, WAR, s.relation))
    s.wish = torch.where(pair, WAR, s.wish)
    told = pair & (s.hall > 0)[:, None]
    s.news[:, words.WAR] = torch.where(told.any(2), told.long().argmax(2) + 1, 0)


def _romance(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    """Everybody grown likes everybody here so much that whoever talks to another may marry."""
    who = _people(s, _where(land, s, spot)[1])
    s.bond = torch.where(who[:, :, None] & who[:, None], s.bond.clamp(min=0.58), s.bond)
    s.mood = torch.where(who & (s.age >= GROWN), ties.MOOD, s.mood)


def _feud(land: Land, s: State, spot: Spot, dice: Dice) -> None:
    """The two largest families here begin to hate each other."""
    who = _people(s, _where(land, s, spot)[1])
    count = torch.zeros(land.worlds, ties.FAMILIES, device=land.device)
    most, which = count.scatter_add_(1, s.family, who.float()).topk(2, 1)
    there = most[:, 1] > 0
    one, other = which.unbind(1)
    for a, b in ((one, other), (other, one)):
        s.feud[land.world[there], a[there], b[there]] = 1.0


def _touched(land: Land, s: State, under: Tensor) -> Tensor:
    count = torch.zeros(land.worlds, land.kingdoms + 1, dtype=torch.int64, device=land.device)
    return (count.scatter_add_(1, s.owner, under.long())[:, 1:] > 0) & (s.hall > 0)


def _law(number: int) -> Act:
    def switch(land: Land, s: State, spot: Spot, dice: Dice) -> None:
        s.law = s.law.clone()
        s.law[spot.world, number] ^= True

    return switch


_ALL = cast(
    "tuple[tuple[str, str, str, float, Act], ...]",
    (
        ("raise", "Lift the land, up to a mountain", "Land", 2, _raise),
        ("lower", "Lower the land, down to the sea", "Land", 2, _lower),
        ("forest", "Let a forest grow", "Land", 3, _forest),
        ("meadow", "Grass and berries", "Land", 3, _meadow),
        ("rocks", "Hills with rocks and ore", "Land", 2, _rocks),
        ("people", "Eight people, who begin a kingdom on free land", "Life", 0.5, _settle),
        ("deer", "Four deer", "Life", 0.5, _deer),
        ("wolves", "Four wolves", "Life", 0.5, _wolves),
        ("bless", "Health, food, loyalty and a longer life", "Life", 4, _bless),
        ("harvest", "Everything ripens at once", "Life", 5, _harvest),
        ("teach", "People know more, and their kingdom finds a technique", "Life", 4, _teach),
        ("rain", "A cloud that puts out fires and lets plants grow", "Sky", 5, _rain),
        ("lightning", "One bolt, which sets fire to what it hits", "Sky", 0.5, _lightning),
        ("fire", "Set everything here on fire", "Sky", 1, _fire),
        ("meteor", "It leaves a crater full of ore", "Sky", 3, _meteor),
        ("plague", "A disease that spreads from one to the next", "Sky", 3, _plague),
        ("revolt", "People break away and found their own kingdom", "Crowns", 6, _revolt),
        ("war", "Kingdoms attack each other", "Crowns", 3, _war),
        ("peace", "Kingdoms make peace with everybody", "Crowns", 3, _peace),
        ("romance", "People fall in love, even with their enemies", "Hearts", 3, _romance),
        ("feud", "Two families begin to hate each other", "Hearts", 5, _feud),
        ("hunger", "Whether people need to eat", "Laws", -1, _law(0)),
        ("aging", "Whether people die of old age", "Laws", -1, _law(1)),
        ("wars", "Whether there can be wars", "Laws", -1, _law(2)),
        (
            "disasters",
            "Whether bad things come by themselves",
            "Laws",
            -1,
            _law(3),
        ),
        ("feuds", "Whether people fight for their families", "Laws", -1, _law(4)),
    ),
)
