"""Kingdoms: what rulers decide, what is discovered, who is loyal, how kingdoms begin and end."""

from collections.abc import Mapping
from typing import NamedTuple

import torch
from torch import Tensor

from worldlearner.kit.ticks import Dice

from . import ties, words
from .maps import BEACH, HALL, HOUSE, RUIN
from .state import (
    ALLIANCE,
    CLEVER,
    FIERCE,
    GROWN,
    IRON,
    KNOWLEDGE,
    MEDICINE,
    PEACE,
    REACH,
    SAILING,
    SECOND,
    TILLAGE,
    TOOLS,
    WAR,
    WARS,
    Land,
    State,
    building,
    dry,
)

TURN = 4 * SECOND  # how often rulers decide
CALM = 30 * SECOND  # how long a relation lasts at least
RIVALS = 3  # how many others a ruler deals with, the nearest ones
NEEDS = {IRON: TOOLS, SAILING: TOOLS, MEDICINE: TILLAGE}  # what must be known before


class Rivals(NamedTuple):
    who: Tensor
    """`[worlds, kingdoms, RIVALS]`"""
    there: Tensor
    far: Tensor


def rivals(land: Land, s: State) -> Rivals:
    here = s.hall > 0
    far = land.steps(s.seat[:, :, None], s.seat[:, None]).float()
    far = far.masked_fill(~here[:, None], 1e4).masked_fill(land.own, 1e5)
    near, who = far.topk(RIVALS, dim=2, largest=False)
    return Rivals(who, (near < 1e4) & here[..., None], near)


def rule(land: Land, s: State, act: Mapping[str, Tensor]) -> None:
    """Rulers say what they want, and the relations between kingdoms follow from it."""
    turn = (s.hall > 0) & (s.clock % TURN == 0)[:, None]
    known = rivals(land, s)
    said = torch.stack([act[name] for name in ("nearest", "second", "third")], 2)
    fresh = torch.full_like(s.wish, PEACE)
    fresh = fresh.scatter(2, known.who, said.where(known.there, PEACE))
    s.wish = torch.where(turn[..., None], fresh, s.wish)
    s.focus = torch.where(turn, act["focus"], s.focus)
    s.rations = torch.where(turn, act["rations"], s.rations)
    s.studies = torch.where(turn, act["study"], s.studies)

    now, calm = s.relation, s.since > CALM
    here = s.hall > 0
    war = (s.wish == WAR) & s.law[:, WARS, None, None] & here[:, None] & here[..., None]
    either, friends = war | war.mT, (s.wish == ALLIANCE) & (s.wish.mT == ALLIANCE)
    friends = friends & ~at_feud(s)
    new = torch.where((now == PEACE) & friends, ALLIANCE, now)
    new = torch.where((now == ALLIANCE) & calm & ~friends, PEACE, new)
    new = torch.where((now == PEACE) & calm & either, WAR, new)
    new = torch.where((now == WAR) & calm & ~either, PEACE, new)
    new = torch.where((now == WAR) & ~s.law[:, WARS, None, None], PEACE, new)
    # Allies come to help whoever is attacked.
    declared = (new == WAR) & (now != WAR) & war
    called = (declared.float() @ (now == ALLIANCE).float()) > 0
    new = torch.where((called | called.mT) & (now == PEACE), WAR, new)
    relate(land, s, new)
    news(s, words.WAR, declared)


def at_feud(s: State) -> Tensor:
    """`[worlds, kingdoms, kingdoms]`: whose ruling families are in a feud. They never ally."""
    k = s.house.shape[1]
    one, other = s.house[:, :, None].expand(-1, -1, k), s.house[:, None].expand(-1, k, -1)
    return ties.houses_at_feud(s, one, other)


def relate(land: Land, s: State, new: Tensor) -> None:
    here = s.hall > 0
    new = new.where(here[:, None] & here[..., None] & ~land.own, PEACE)
    changed = new != s.relation
    once = changed & torch.ones_like(land.own).triu()
    news(s, words.PEACE, once & (s.relation == WAR) & (new == PEACE))
    news(s, words.ALLIED, once & (new == ALLIANCE))
    s.since = (s.since + 1).masked_fill(changed, 0)
    s.relation = new


def news(s: State, what: int, about: Tensor) -> None:
    """`about` is `[worlds, kingdoms, others]`. Only one of the others is told."""
    s.news[:, what] = torch.where(about.any(2), about.long().argmax(2) + 1, s.news[:, what])


def possible(s: State) -> Tensor:
    """`[worlds, kingdoms, 6]`: what can be studied next. Everything, if nothing is left."""
    ready = ~s.knows
    for later, earlier in NEEDS.items():
        ready[..., later] &= s.knows[..., earlier]
    return ready | ~ready.any(2, keepdim=True)


def price(s: State) -> Tensor:
    return 25.0 + 20.0 * s.knows.sum(2)


def discover(land: Land, s: State, studied: Tensor) -> Tensor:
    """Add what was studied. Returns which kingdoms found something new."""
    size = land.sum(s, s.alive).clamp(min=1)
    wise = land.sum(s, s.skills[..., KNOWLEDGE]) / size
    clever = s.gifts[..., CLEVER].gather(1, s.king)
    allies = (s.relation == ALLIANCE).sum(2)
    s.insight = s.insight + (studied + 0.0008 * size * wise) * (0.8 + 0.4 * clever + 0.2 * allies)
    can = possible(s)
    chosen = s.studies[..., None]
    target = torch.where(can.gather(2, chosen)[..., 0], s.studies, can.long().argmax(2))
    found = (s.hall > 0) & ~s.knows.all(2) & (s.insight >= price(s))
    s.insight = (s.insight - price(s) * found).clamp(min=0, max=200)
    s.knows = s.knows | (torch.nn.functional.one_hot(target, 6).bool() & found[..., None])
    s.news[:, words.LEARNED] = torch.where(found, target + 1, 0)
    return found


# Kings and loyalty


def crown(land: Land, s: State, silent: bool = False) -> None:
    """Wherever the ruler has died, a child follows, or somebody else of the family. If there is
    nobody, it is the wisest of all, and another family rules from then on."""
    lost = ~s.alive.gather(1, s.king) | (s.side.gather(1, s.king) != land.sides)
    lost = lost & (s.hall > 0)
    worth = s.gifts[..., CLEVER] + s.skills[..., KNOWLEDGE] + 1.0 * (s.age >= GROWN) + 0.01
    ours = (s.side[:, None] == land.sides[None, :, None]) & s.alive[:, None]
    child = (s.parents[:, None] == s.king[:, :, None, None]).any(3)
    family = s.family[:, None] == s.house[:, :, None]
    heir = ((worth[:, None] + 9 * child + 4 * family) * ours).argmax(2)
    house = s.family.gather(1, heir)
    same = house == s.house
    s.king = torch.where(lost, heir, s.king)
    s.house = torch.where(lost, house, s.house)
    if not silent:
        told = torch.where(same, 1, 2)
        s.news[:, words.CROWNED] = torch.where(lost & ours.any(2), told, 0)


def please(land: Land, s: State) -> None:
    """How loyal people are drifts to what their life is like."""
    far = land.steps(s.at, land.of(s, s.seat)).clamp(max=45) / 45
    same = s.folk == s.folk.gather(1, land.of(s, s.king))
    wars = land.of(s, (s.relation == WAR).any(2)).float()
    # Large kingdoms are harder to hold together.
    size = land.of(s, land.sum(s, s.alive))
    good = 0.8 - 0.35 * ((size - 25) / 60).clamp(0, 1)
    good = good + 0.15 * (land.of(s, s.rations) - 1) - 0.25 * ~same - 0.45 * far
    good = good - 0.4 * (s.fed < 0.2) - 0.1 * wars
    good = good + 0.15 * land.of(s, s.gifts[..., CLEVER].gather(1, s.king))
    good = good - 0.2 * (s.gifts[..., FIERCE] - 0.5)
    # Whoever is loved stays, and nobody likes to be ruled by a family that killed their own.
    house = land.of(s, s.house)
    good = good + 0.15 * (s.joy - 0.6) + 0.2 * (s.family == house)
    good = good - 0.3 * ties.houses_at_feud(s, s.family, house)
    s.loyalty = (s.loyalty + 0.005 * (good - s.loyalty)).clamp(0, 1)


def rebel(land: Land, s: State, dice: Dice) -> Tensor:
    """People who are far from loyal may follow one of them into a kingdom of their own.

    Returns which kingdoms lost them.
    """
    angry = s.alive & (s.loyalty < 0.42) & (s.age >= GROWN)
    many = (land.sum(s, angry) >= 5) & (land.sum(s, s.alive) >= 14) & (s.hall > 0)
    many = many & (dice.uniform(0, 1, land.kingdoms) < 0.01)
    parent = many.long().argmax(1)
    really = many.any(1) & (dry(s.ground.gather(1, s.at)) & angry).any(1)
    title = dice.whole(len(words.TITLES), 1)  # always, or all worlds would depend on each other
    if not bool(really.any()):
        return torch.zeros_like(many)
    away = land.steps(s.at, s.seat.gather(1, parent[:, None])) > 6
    ours = s.alive & (s.side == parent[:, None] + 1)
    leads = ours & angry & away & dry(s.ground.gather(1, s.at)) & ~ties.ruling(land, s)
    leader = ((1.1 - s.loyalty) * leads).argmax(1)
    seat = s.at.gather(1, leader[:, None])[:, 0]
    near = land.steps(s.at, seat[:, None]) <= 14
    kin = s.family == s.family.gather(1, leader[:, None])
    follows = ours & near & ((s.loyalty < 0.55) | (kin & (s.loyalty < 0.7)))
    # Nobody leaves without the one they married.
    follows = follows | (ours & (s.spouse >= 0) & follows.gather(1, s.spouse.clamp(min=0)))
    follows = follows & ~ties.ruling(land, s)
    really = really & leads.any(1) & (follows.sum(1) >= 5)
    number, really = found(land, s, really, seat, leader, follows, parent, title)
    from_whom = torch.zeros_like(s.news[:, 0]).scatter_(1, number[:, None], parent[:, None] + 1)
    s.news[:, words.REVOLT] = from_whom * really[:, None]
    lost = torch.zeros_like(many).scatter_(1, parent[:, None], really[:, None])
    return lost


# How kingdoms begin and end


def found(
    land: Land,
    s: State,
    really: Tensor,
    seat: Tensor,
    leader: Tensor,
    members: Tensor,
    parent: Tensor | None,
    title: Tensor,
) -> tuple[Tensor, Tensor]:
    """A new kingdom in each world where it `really` begins and has a place.

    Its people are `members`. With a `parent`, it takes land and knowledge from there, and the two
    are at war. Returns which one it is, and where it worked.
    """
    free = (s.hall <= 0) & s.vacant
    number = free.long().argmax(1)
    really = really & free.any(1)
    one = torch.zeros_like(free).scatter_(1, number[:, None], really[:, None])
    members = members & really[:, None]
    s.side = torch.where(members, number[:, None] + 1, s.side)
    s.loyalty = torch.where(members, 0.9, s.loyalty)

    far = land.steps(land.spread, seat[:, None])
    take = (far <= REACH + 1) & (s.ground >= BEACH) & (s.owner == 0)
    if parent is not None:
        other = pick(s.seat, parent)
        close = far < land.steps(land.spread, other[:, None])
        take = take | (close & (far <= 14) & (s.owner == parent[:, None] + 1))
    s.owner = torch.where(take & really[:, None], number[:, None] + 1, s.owner)
    s.thing = torch.where((far == 0) & really[:, None], HALL, s.thing)

    s.hall = s.hall.masked_fill(one, 1.0)
    s.vacant = s.vacant & ~one
    s.seat = torch.where(one, seat[:, None], s.seat)
    s.king = torch.where(one, leader[:, None], s.king)
    s.house = torch.where(one, s.family.gather(1, leader[:, None]), s.house)
    s.title = torch.where(one, title, s.title)
    s.insight = s.insight.masked_fill(one, 0)
    s.focus, s.rations = s.focus.masked_fill(one, 0), s.rations.masked_fill(one, 1)
    begin = torch.tensor([12.0, 12.0, 5.0], device=land.device)
    s.stock = torch.where(one[..., None], begin, s.stock)
    knows = torch.zeros_like(s.knows)
    either = one[:, None] | one[..., None]
    relation = s.relation.masked_fill(either, PEACE)
    if parent is not None:
        line = parent[:, None, None]
        knows = s.knows.gather(1, line.expand(-1, 1, 6)).expand_as(s.knows)
        from_it = torch.zeros_like(one).scatter_(1, parent[:, None], really[:, None])
        pair = (one[..., None] & from_it[:, None]) | (from_it[..., None] & one[:, None])
        relation = torch.where(pair & s.law[:, WARS, None, None], WAR, relation)
    s.knows = torch.where(one[..., None], knows, s.knows)
    s.relation, s.wish = relation, s.wish.masked_fill(either, PEACE)
    s.since = s.since.masked_fill(either, 0)
    if parent is None:
        s.news[:, words.FOUNDED] = torch.where(one, 1, s.news[:, words.FOUNDED])
    return number, really


def pick(values: Tensor, which: Tensor) -> Tensor:
    return values.gather(1, which[:, None])[:, 0]


def conquer(land: Land, s: State, force: Tensor) -> tuple[Tensor, Tensor]:
    """Kingdoms whose hall was torn down go to whoever did most of it: land, people and knowledge.

    `force` is `[worlds, kingdoms, kingdoms]`: how hard each hall was hit by each of the others.
    Returns which fell, and how many each kingdom won.
    """
    fallen = (s.hall <= 0) & (force.sum(2) > 0)
    won = torch.zeros_like(s.hall)
    if not bool(fallen.any()):
        return fallen, won
    fallen = fallen & (fallen.cumsum(1) == 1)  # only one falls in a tick
    winner = force.argmax(2)
    won = won.scatter_add_(1, winner, fallen.float())
    nobody = torch.zeros_like(winner[:, :1])
    become = torch.cat([nobody, torch.where(fallen, winner + 1, land.sides)], 1)
    beaten = land.of(s, fallen) & s.alive
    s.loyalty = torch.where(beaten, s.loyalty.clamp(max=0.3), s.loyalty)
    gone = torch.cat([nobody.bool(), fallen], 1).gather(1, s.owner)
    s.thing = torch.where(gone & (s.thing == HALL), HOUSE, s.thing)
    spoils = torch.zeros_like(s.stock)
    where = winner[..., None].expand(-1, -1, 3)
    spoils = spoils.scatter_add_(1, where, s.stock * fallen[..., None])
    s.stock = s.stock.masked_fill(fallen[..., None], 0) + spoils
    taught = torch.zeros_like(s.knows, dtype=torch.int64)
    where = winner[..., None].expand(-1, -1, 6)
    s.knows = s.knows | (taught.scatter_add_(1, where, (s.knows & fallen[..., None]).long()) > 0)
    s.owner, s.side = become.gather(1, s.owner), become.gather(1, s.side)
    s.hall = s.hall.masked_fill(fallen, -1)
    s.news[:, words.FELL] = torch.where(fallen, winner + 1, s.news[:, words.FELL])
    return fallen, won


def abandon(land: Land, s: State) -> None:
    """A kingdom without people is gone, and its land is free again."""
    gone = (s.hall > 0) & (land.sum(s, s.alive) == 0)
    s.hall = s.hall.masked_fill(gone, -1)
    nobody = land.kingdoms + 1
    s.news[:, words.FELL] = torch.where(gone, nobody, s.news[:, words.FELL])
    left = torch.cat([torch.zeros_like(gone[:, :1]), s.hall <= 0], 1).gather(1, s.owner)
    s.thing = torch.where(left & building(s.thing), RUIN, s.thing)
    s.owner = s.owner.masked_fill(left, 0)
