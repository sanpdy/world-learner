"""What happens by itself: plants, animals, weather, fire and disease."""

import torch
from torch import Tensor

from worldlearner.kit.ticks import Dice

from . import words
from .maps import (
    BARE,
    BEACH,
    BUSH,
    FOREST,
    GREEN,
    HALL,
    HILLS,
    HOUSE,
    NOTHING,
    ORE,
    PLOWED,
    RIPE,
    RUIN,
    SCHOOL,
    SEA,
    STUMP,
    TOWER,
    TREE,
)
from .state import (
    BLAST,
    CLOUD,
    DISASTERS,
    FAR,
    HARDY,
    LIGHTNING,
    MEDICINE,
    METEOR,
    SECOND,
    THINGS,
    Land,
    State,
    building,
    deer_places,
)

TENDED = 1.5  # fields that a person can look after
ILL = 20 * SECOND
# How easily each thing burns, and what is left of it.
BURNS = {
    TREE: 1.0,
    STUMP: 0.4,
    BUSH: 0.7,
    BARE: 0.5,
    GREEN: 0.3,
    RIPE: 1.0,
    HOUSE: 0.35,
    SCHOOL: 0.3,
}
ASHES = {RIPE: PLOWED, GREEN: PLOWED, HOUSE: RUIN, SCHOOL: RUIN}


def table(values: dict[int, float], like: Tensor) -> Tensor:
    return torch.tensor([values.get(i, 0) for i in range(THINGS)], device=like.device)


def grow(land: Land, s: State, growth: float, dice: Dice) -> None:
    luck, t = dice.uniform(0, 1, land.squares), s.thing
    wet = growth * torch.where(under_clouds(land, s), 6.0, 1.0)
    for old, new, pace in (
        (STUMP, TREE, 0.02),
        (BARE, BUSH, 0.006),
        (PLOWED, GREEN, 0.02),
        (GREEN, RIPE, 0.02),
        (RUIN, NOTHING, 0.01),
    ):
        t = torch.where((s.thing == old) & (luck < pace * wet), new, t)
    # Forests come back on land that nobody uses.
    wild = (s.ground == FOREST) & (s.owner == 0) & (s.thing == NOTHING)
    s.thing = torch.where(wild & (luck < 0.002 * wet), STUMP, t)
    s.worn = (s.worn * 0.994).clamp(max=60)


def neglect(land: Land, s: State, fields: Tensor, room: Tensor, dice: Dice) -> None:
    """Nature takes back the fields and houses of which a kingdom has too many."""
    luck = dice.uniform(0, 1, land.squares)
    nobody = torch.full_like(fields[:, :1], 9)
    wild = torch.cat([nobody, fields / TENDED], 1).gather(1, s.owner) > 1.3
    empty = torch.cat([nobody, room], 1).gather(1, s.owner) > 2.2
    crops = (s.thing >= PLOWED) & (s.thing <= RIPE)
    s.thing = torch.where(crops & wild & (luck < 0.01), NOTHING, s.thing)
    s.thing = torch.where((s.thing == HOUSE) & empty & (luck < 0.004), RUIN, s.thing)
    left = (s.thing >= HALL) & (s.thing <= TOWER) & (s.owner == 0)
    s.thing = torch.where(left & (luck < 0.02), RUIN, s.thing)


# Fire


def burn(land: Land, s: State, dice: Dice) -> Tensor:
    """Fire spreads and goes out. Returns how much it hurts everybody."""
    luck = dice.uniform(0, 1, land.squares)
    fuel = table(BURNS, s.fire).gather(0, s.thing.flatten()).view_as(s.thing)
    burning = s.fire > 0
    catches = land.next_to(burning) & ~burning & (luck < 0.075 * fuel)
    ends = s.fire == 1
    left = table({**{k: 0 for k in BURNS}, **ASHES}, s.thing).gather(0, s.thing.flatten())
    s.thing = torch.where(ends & (fuel > 0), left.view_as(s.thing), s.thing)
    lasts = torch.where(building(s.thing), 28, 12)
    s.fire = torch.where(catches, lasts, (s.fire - 1).clamp(min=0))
    s.fire = s.fire.masked_fill(under_clouds(land, s) | (s.ground <= SEA), 0)
    return 0.05 * (s.fire.gather(1, s.at) > 0)


def ignite(s: State, where: Tensor) -> None:
    """Set these squares on fire, if there is ground to burn on."""
    s.fire = torch.where(where & (s.ground >= BEACH), s.fire.clamp(min=14), s.fire)


# The sky


def under_clouds(land: Land, s: State) -> Tensor:
    close = land.around(s.sky_at) <= s.sky_size[..., None]
    return (close & (s.sky == CLOUD)[..., None]).any(1)


def appear(s: State, what: int, where: Tensor, really: Tensor, size: Tensor, left: int) -> None:
    """Something appears in the sky of each world where it `really` does."""
    place = (s.sky > 0).long().argmin(1, keepdim=True)
    here = torch.zeros_like(s.sky, dtype=torch.bool).scatter_(1, place, really[:, None])
    s.sky = s.sky.masked_fill(here, what)
    s.sky_at = torch.where(here, where[:, None], s.sky_at)
    s.sky_size = torch.where(here, size[:, None], s.sky_size)
    s.sky_left = s.sky_left.masked_fill(here, left)


def weather(land: Land, s: State, dice: Dice) -> Tensor:
    """Clouds drift, and what falls comes down. Returns how much it hurts everybody."""
    luck, where = dice.uniform(0, 1, 4), dice.whole(land.squares, 3)
    some = torch.ones_like(s.clock)
    appear(s, CLOUD, where[:, 0], luck[:, 0] < 1 / (45 * SECOND), 5 * some, 14 * SECOND)
    bad = s.law[:, DISASTERS]
    strike(s, where[:, 1], bad & (luck[:, 1] < 1 / (70 * SECOND)))
    appear(s, METEOR, where[:, 2], bad & (luck[:, 2] < 1 / (1200 * SECOND)), 3 * some, 6)

    s.sky_left = (s.sky_left - 1).clamp(min=0)
    drifts = (s.sky == CLOUD) & (s.sky_at % land.columns < land.columns - 1)
    s.sky_at = s.sky_at + (drifts & (luck[:, 3:] < 0.2)).long()
    lands = (s.sky == METEOR) & (s.sky_left == 0)
    s.sky = torch.where(lands, BLAST, s.sky.masked_fill(s.sky_left == 0, 0))
    s.sky_left = s.sky_left.masked_fill(lands, 4)
    if not bool(lands.any()):
        return torch.zeros_like(s.fed)
    far = land.around(s.sky_at).masked_fill(~lands[..., None], FAR)
    hit = (far <= s.sky_size[..., None]).any(1)
    edge = (far <= s.sky_size[..., None] + 1).any(1) & ~hit
    s.thing = torch.where(hit & (s.thing != HALL), NOTHING, s.thing)
    s.ground = torch.where((far == 0).any(1) & (s.ground >= BEACH), HILLS, s.ground)
    s.thing = torch.where((far == 0).any(1) & (s.ground >= BEACH) & (s.thing != HALL), ORE, s.thing)
    ignite(s, edge)
    struck = (far == 0).any(1) | hit
    halls = torch.where(struck.gather(1, s.seat) & (s.hall > 0), s.hall * 0.4, s.hall)
    s.hall = halls
    return 2.0 * hit.gather(1, s.at)


def strike(s: State, where: Tensor, really: Tensor) -> None:
    """Lightning, which sets fire to what it hits."""
    appear(s, LIGHTNING, where, really, torch.ones_like(where), 3)
    here = torch.zeros_like(s.thing, dtype=torch.bool).scatter_(1, where[:, None], really[:, None])
    ignite(s, here)


# Disease


def sicken(land: Land, s: State, close: Tensor, dice: Dice) -> Tensor:
    """The sick infect who is beside them. Returns how much it hurts everybody."""
    luck, ill = dice.uniform(0, 1, land.people), s.sick > 0
    weak = 1.25 - s.gifts[..., HARDY]
    cured = land.of(s, s.knows[..., MEDICINE])
    risk = 0.05 * weak * torch.where(cured, 0.3, 1.0)
    caught = (close & ill[:, None]).any(2) & (s.sick == 0) & (luck < risk)
    # It begins where many live closely together.
    crowd = land.sum(s, s.alive) > 40
    breaks = s.law[:, DISASTERS] & (dice.uniform(0, 1) < 0.00025)
    begins = breaks[:, None] & crowd.any(1)[:, None] & land.of(s, crowd) & s.alive
    begins = begins & (begins.cumsum(1) == 1)
    told = land.sum(s, begins) > 0
    s.news[:, words.PLAGUE] = torch.where(told, 1, s.news[:, words.PLAGUE])
    after = torch.where(s.sick == 1, -5 * ILL, s.sick - s.sick.sign())
    s.sick = torch.where(s.alive & (caught | begins), ILL, after)
    return 0.009 * weak * torch.where(cured, 0.5, 1.0) * ill


# Animals


def roam(land: Land, s: State, growth: float, dice: Dice) -> Tensor:
    """Deer graze and multiply, and wolves hunt them. Returns how much wolves hurt everybody."""
    count = s.beast.shape[1]
    if not count:
        return torch.zeros_like(s.fed)
    slots = torch.arange(count, device=land.device)
    deer = slots < deer_places(count)
    here, luck = s.beast >= 0, dice.uniform(0, 1, count, 3)
    hungry = here & ~deer & (s.beast < 0.6)

    steps = land.beside(s.beast_at)
    every = land.world[:, None, None]
    scent = s.near[:, 3].flatten(1)[every, steps].float() * hungry[..., None]
    ground, thing = s.ground[every, steps], s.thing[every, steps]
    bad = (ground < BEACH) | (ground > HILLS) | building(thing) | (s.fire[every, steps] > 0)
    # Animals keep away from villages.
    shy = 2.0 * (s.owner[every, steps] > 0)
    chosen = scent + shy + dice.uniform(0, 3, count, 4) * torch.where(hungry, 0.3, 1.0)[..., None]
    chosen = (chosen + 1000 * bad).argmin(2, keepdim=True)
    moves = here & (luck[..., 0] < torch.where(deer, 0.3, 0.75)) & ~bad.gather(2, chosen)[..., 0]
    s.beast_at = torch.where(moves, steps.gather(2, chosen)[..., 0], s.beast_at)

    far = land.steps(s.beast_at[:, :, None], s.beast_at[:, None])
    reach = (far <= 1) & hungry[:, :, None] & (deer & here)[:, None]
    caught = reach & (luck[..., 1] < 0.3)[..., None]
    eats = caught.any(2)
    s.beast = torch.where(eats, 1.0, torch.where(deer | ~here, s.beast, s.beast - 1 / 320))
    drowned = s.ground.gather(1, s.beast_at) <= SEA
    burned = s.fire.gather(1, s.beast_at) > 0
    s.beast = s.beast.masked_fill(caught.any(1) | (here & (drowned | burned)), -1)
    s.beast = torch.where((s.beast < 0) & here, -1, s.beast)

    # One of each sort is born at a time, beside another one, or comes from far away.
    for sort, pace, first in ((deer, 0.09 * growth, 1.0), (~deer, 0.003, 0.5)):
        parents = (s.beast >= 0) & sort & (deer | (s.beast > 0.4))
        some = parents.any(1)
        place = ((s.beast < 0) & ~here & sort).long()
        new = (place.argmax(1), place.any(1) & (luck[:, 0, 2] < torch.where(some, pace, 0.004)))
        parent = (luck[..., 1] * parents).argmax(1, keepdim=True)
        wild = (s.thing == TREE) & (s.owner == 0)
        origin = (dice.uniform(0, 1, land.squares) * wild).argmax(1)
        origin = torch.where(some, s.beast_at.gather(1, parent)[:, 0], origin)
        breed(s, new[0], new[1], origin, first)

    # A hungry wolf bites whoever is beside it.
    near = land.steps(s.at[:, :, None], s.beast_at[:, None]) <= 1
    return 0.04 * (near & (hungry & (s.beast >= 0))[:, None]).any(2)


def breed(s: State, slot: Tensor, really: Tensor, where: Tensor, fed: float) -> None:
    here = torch.zeros_like(s.beast, dtype=torch.bool).scatter_(1, slot[:, None], really[:, None])
    s.beast = s.beast.masked_fill(here, fed)
    s.beast_at = torch.where(here, where[:, None], s.beast_at)
    s.beast_born = s.beast_born + here
