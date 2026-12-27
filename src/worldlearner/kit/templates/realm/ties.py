"""Ties between people: families, love, friendship and hate, and feuds that outlive who began them.

How much one person cares for another is a number from -1 to 1, the `bond`. It grows where people
spend time together, above all if they talk, and some never get along. Two who like each other well
enough marry. Children take the name of their older parent. If somebody is killed, everybody who
loved them hates the killer, and the two families begin a feud, which a marriage can end.
"""

from typing import NamedTuple

import torch
from torch import Tensor

from worldlearner.kit.ticks import Dice

from . import words
from .state import FEUDS, FIERCE, GROWN, SECOND, Land, State

NOBODY = -1
FAMILIES = len(words.FAMILIES)
FRIENDS, RIVALS = 0.6, -0.5  # what a bond is called from here on
LOVE = 0.45  # what both need to feel before they marry
HATE = -0.6  # enough to fight about
FEUD, TRUCE = 0.6, 0.2  # where a feud between families begins and ends
LARGE = 0.15  # of everybody. From so large a family, couples found new ones
MOOD = 4 * SECOND  # how long it shows


class Company(NamedTuple):
    """Who is around whom, worked out once for everything that needs it: `[worlds, people, people]`.

    These tables are large, so they hold small numbers.
    """

    close: Tensor
    far: Tensor
    kin: Tensor
    feud: Tensor
    foes: Tensor
    """Whether their kingdoms are at war."""
    hates: Tensor
    """Whether the first would fight the second, whatever their kingdoms say."""
    talks: Tensor
    """Whether they are beside each other and on speaking terms."""


def begin(land: Land, s: State, kingdoms: int, dice: Dice) -> None:
    """The first families, a few in each kingdom, and the first couples."""
    each = max(2, min(6, FAMILIES // kingdoms))
    names = dice.uniform(0, 1, FAMILIES).argsort(1)
    row = land.slots // kingdoms
    s.family = names.gather(1, (s.side - 1) * each + row % each)
    beside = torch.where(row % 2 == 0, land.slots + kingdoms, land.slots - kingdoms)
    there = beside < land.people
    beside = beside.clamp(max=land.people - 1).expand(land.worlds, -1)
    grown = s.alive & (s.age >= GROWN)
    luck = dice.uniform(0, 1, land.people)
    luck = torch.where(row % 2 == 0, luck, luck.gather(1, beside))
    weds = grown & grown.gather(1, beside) & there & (luck < 0.6)
    s.spouse = torch.where(weds, beside, NOBODY)
    s.bond = 0.35 * _pairs(s.family) * _both(s.alive) * _pairs(s.side)
    s.bond = _set(s.bond, s.spouse, 0.9)


def meet(land: Land, s: State) -> Company:
    """Who is close to whom, and who gets along."""
    x = (s.at % land.columns).to(torch.int16)
    y = torch.div(s.at, land.columns, rounding_mode="floor").to(torch.int16)
    across, down = (x[:, :, None] - x[:, None]).abs(), (y[:, :, None] - y[:, None]).abs()
    others = _both(s.alive) & ~torch.eye(land.people, dtype=torch.bool, device=land.device)
    close = (torch.maximum(across, down) <= 1) & others
    kin = kinship(land, s)
    feud = between(s.feuding, s.family)
    foes = between(land.at_war(s), s.side)
    fights = _both(s.age >= GROWN) & s.law[:, FEUDS, None, None]
    hates = ((s.bond < HATE) | feud) & ~kin & fights
    talks = close & ~foes & ~hates & ~hates.mT
    return Company(close, across + down, kin, feud, foes, hates, talks)


def dearest(land: Land, s: State, known: Company) -> tuple[Tensor, Tensor]:
    """Whom each would like to visit, or NOBODY, and how far that is."""
    single = (s.age >= GROWN) & (s.spouse == NOBODY)
    courts = _both(single) & ~known.kin & (liking(s, known) > LOVE)
    wants = s.bond + 0.35 * courts - known.far / 60
    married = (s.spouse >= 0)[..., None]
    wants = wants.scatter_add(2, s.spouse.clamp(min=0)[..., None], 0.3 * married)
    never = known.foes | known.hates | known.hates.mT | (known.far > 50) | ~_both(s.alive)
    never = never | torch.eye(land.people, dtype=torch.bool, device=land.device)
    best, who = wants.masked_fill(never, -9).max(2)
    way = known.far.gather(2, who[..., None])[..., 0].long()
    return torch.where(best > 0, who, NOBODY), way


def between(table: Tensor, which: Tensor) -> Tensor:
    """`[worlds, people, people]`: what a table of groups says about the groups of two people."""
    count, people = table.shape[2], which.shape[1]
    rows = table.gather(1, which[..., None].expand(-1, -1, count))
    return rows.gather(2, which[:, None].expand(-1, people, -1))


def kinship(land: Land, s: State) -> Tensor:
    """`[worlds, people, people]`: whether two have the same family or are parent and child."""
    child = torch.zeros_like(s.bond, dtype=torch.bool)
    for parent in s.parents.unbind(2):
        child[land.every, land.slots, parent.clamp(min=0)] |= parent >= 0
    return _pairs(s.family.to(torch.int16)) | child | child.mT


def liking(s: State, known: Company) -> Tensor:
    """What a bond becomes if two spend their lives side by side.

    Fierce people and gentle ones seldom get along. Beyond that it is a matter of luck, but always
    the same for the same two.
    """
    wild, name = s.gifts[..., FIERCE], s.name.to(torch.int16)
    luck = (37 * (name[:, :, None] + name[:, None]) + name[:, :, None] * name[:, None]) & 63
    wide = (wild[:, :, None] - wild[:, None]).abs()
    like = luck * (1.4 / 63) - 0.35 - 0.8 * wide
    return (like + 0.5 * known.kin - 1.4 * known.feud).clamp(-1, 1)


def mingle(land: Land, s: State, talks: Tensor, known: Company, dice: Dice) -> Tensor:
    """Bonds grow, fade and break. Those who talk learn from each other, and some marry.

    Returns who married in this tick.
    """
    # Everybody who wants to talk picks somebody beside them, more likely a friend.
    luck = (dice.uniform(0, 1, land.people, 1) + dice.uniform(0, 1, 1, land.people)) % 1
    score, partner = (s.bond + 0.5 * luck).masked_fill(~known.talks, -9).max(2)
    talking = talks & (score > -9)
    pair = torch.zeros_like(known.close).scatter_(2, partner[..., None], talking[..., None])
    pair = pair | pair.mT
    like = liking(s, known)
    before = s.bond
    pull = torch.where(pair, 0.05, 0.003 * known.close)
    bond = before + pull * (like + 0.15 * pair - before)
    # Apart from each other, people forget, but never quite whom they belong to.
    home = _set(0.35 * known.kin, s.spouse, 0.7)
    bond = torch.where(known.close, bond, bond + 0.0008 * (home - bond))

    # What has a name lasts.
    friends = (bond >= FRIENDS) & (before < FRIENDS)
    rivals = (bond <= RIVALS) & (before > RIVALS)
    s.bond = torch.where(friends, FRIENDS + 0.15, torch.where(rivals, RIVALS - 0.2, bond))
    tell(s, words.FRIENDS, friends & ~known.kin)
    tell(s, words.RIVALS, rivals)

    theirs = s.skills.gather(1, partner[..., None].expand_as(s.skills))
    taught = 0.012 * (theirs - s.skills).clamp(min=0)
    s.skills = s.skills + taught * talking[..., None]
    return _marry(land, s, pair, known, dice)


def _marry(land: Land, s: State, pair: Tensor, known: Company, dice: Dice) -> Tensor:
    single = s.alive & (s.age >= GROWN) & (s.spouse == NOBODY)
    both = torch.minimum(s.bond, s.bond.mT)
    may = pair & known.talks & (both > LOVE) & _both(single) & ~known.kin
    value, other = (both * may).max(2)
    luck = dice.uniform(0.1, 1, FAMILIES)  # always, or all worlds would depend on each other
    weds = (value > 0) & (other.gather(1, other) == land.slots)
    if not bool(weds.any()):
        return weds
    s.spouse = torch.where(weds, other, s.spouse)
    s.bond = _set(s.bond, torch.where(weds, other, NOBODY), 1.0)
    s.mood = s.mood.masked_fill(weds, MOOD)
    told = torch.where(weds, other + 1, 0)
    s.deeds[:, words.WED] = told

    # They live in the same kingdom from now on. Rulers stay where they rule.
    rules = ruling(land, s)
    theirs = s.side.gather(1, other)
    moves = weds & (theirs != s.side) & ~rules
    moves = moves & (rules.gather(1, other) | (land.slots > other))
    s.side = torch.where(moves, theirs, s.side)
    s.loyalty = torch.where(moves, 0.7, s.loyalty)

    # Their families have to get along.
    mine, others = s.family, s.family.gather(1, other)
    calm = torch.zeros(land.worlds, FAMILIES**2, device=land.device)
    calm = calm.scatter_add_(1, mine * FAMILIES + others, weds.float()).view_as(s.feud)
    s.feud = torch.where(calm > 0, 0.25 * s.feud, s.feud)

    # From a large family, a couple may found a new one.
    count = members(land, s)
    large = count > (LARGE * count.sum(1, keepdim=True)).clamp(min=8)
    first = weds & (land.slots < other)
    leave = first & (large.gather(1, mine) | large.gather(1, others))
    leave = leave & (leave.cumsum(1) == 1) & (count == 0).any(1, keepdim=True)
    fresh = ((count == 0) * luck).argmax(1, keepdim=True)
    leave = leave | (leave.gather(1, other) & weds)
    s.family = torch.where(leave, fresh, s.family)
    return weds


def born(land: Land, s: State, new: Tensor, one: Tensor, two: Tensor) -> None:
    """Give children their parents. `two` is NOBODY where there is only one."""
    other = torch.where(two >= 0, two, one)
    older = torch.where(s.age.gather(1, one) >= s.age.gather(1, other), one, other)
    s.family = torch.where(new, s.family.gather(1, older), s.family)
    s.spouse = s.spouse.masked_fill(new, NOBODY)
    s.parents = torch.where(new[..., None], torch.stack([one, two], 2), s.parents)
    s.bond = _set(s.bond, torch.where(new, one, NOBODY), 0.8, back=True)
    s.bond = _set(s.bond, torch.where(new, two, NOBODY), 0.8, back=True)
    s.mood = s.mood.masked_fill(new, 0)
    s.deeds[:, words.BORN] = torch.where(new, one + 1, 0)


def mourn(land: Land, s: State, before: Tensor, blows: Tensor) -> None:
    """Whoever loved the dead hates who killed them, and so do whole families.

    `before` says who was alive, and `blows` is `[worlds, people, people]`: how hard the first hit
    the second.
    """
    dead = before & ~s.alive
    hardest, killer = blows.max(1)
    killed = dead & (hardest > 0)
    s.deeds[:, words.DIED] = torch.where(dead, torch.where(killed, killer, land.people) + 1, 0)
    left = (s.spouse >= 0) & dead.gather(1, s.spouse.clamp(min=0)) & s.alive
    s.deeds[:, words.WIDOWED] = torch.where(left, s.spouse + 1, 0)

    # Blows are not forgotten by those who live, and murder by nobody.
    s.bond = s.bond - 2.5 * blows.mT
    grief = s.bond.clamp(min=0) * killed[:, None]
    hate = torch.zeros_like(s.bond).scatter_add_(2, killer[:, None].expand_as(grief), grief)
    s.bond = (s.bond - 1.3 * hate).clamp(-1, 1) * _both(s.alive)
    mine, theirs = s.family, s.family.gather(1, killer)
    war = land.at_war(s)[land.every, s.side, s.side.gather(1, killer)]
    much = torch.where(war, 0.1, 0.7) * (killed & (mine != theirs))
    grown = torch.zeros(land.worlds, FAMILIES**2, device=land.device)
    grown = grown.scatter_add_(1, mine * FAMILIES + theirs, much).view_as(s.feud)
    s.feud = ((s.feud + grown + grown.mT) * 0.9994).clamp(max=1)

    there = members(land, s) > 0
    was = torch.zeros(land.worlds, FAMILIES, device=land.device)
    was = was.scatter_add_(1, s.family, dead.float()) > 0
    s.feud = s.feud * _both(there)
    begun = ~s.feuding & (s.feud > FEUD)
    over = s.feuding & (s.feud < TRUCE)
    s.feuding = (s.feuding | begun) & ~over
    s.saga = torch.zeros_like(s.saga)
    once = torch.ones_like(s.feuding[0]).triu()
    for what, which in ((words.FEUD, begun & once), (words.TRUCE, over & once & _both(there))):
        s.saga[:, what] = torch.where(which.any(2), which.long().argmax(2) + 1, 0)
    s.saga[:, words.ENDED] = (was & ~there).long()

    s.spouse = torch.where(s.alive & _alive(s, s.spouse), s.spouse, NOBODY)
    parents = _alive(s, s.parents.flatten(1)).view_as(s.parents)
    s.parents = torch.where(parents, s.parents, NOBODY)
    s.mood = s.mood - s.mood.sign()


def belonging(s: State) -> Tensor:
    """`[worlds, people]`: from 0 for the lonely to nearly 1 for those with many who care."""
    return (1 - torch.exp(-(s.bond - 0.25).clamp(min=0).sum(2))) * s.alive


def children(land: Land, s: State) -> Tensor:
    """`[worlds, people]`: how many living children each has."""
    count = torch.zeros(land.worlds, land.people, device=land.device)
    for parent in s.parents.unbind(2):
        count.scatter_add_(1, parent.clamp(min=0), ((parent >= 0) & s.alive).float())
    return count


def members(land: Land, s: State) -> Tensor:
    """`[worlds, families]`: how many of each family are alive."""
    count = torch.zeros(land.worlds, FAMILIES, device=land.device)
    return count.scatter_add_(1, s.family, s.alive.float())


def ruling(land: Land, s: State) -> Tensor:
    """`[worlds, people]`: who rules a kingdom."""
    who = torch.zeros_like(s.side).scatter_add_(1, s.king, (s.hall > 0).long())
    return (who > 0) & s.alive


def houses_at_feud(s: State, one: Tensor, other: Tensor) -> Tensor:
    """Whether the families ruling two kingdoms are in a feud. Both are `[worlds, ...]`."""
    index = one.flatten(1) * FAMILIES + other.flatten(1)
    return s.feuding.flatten(1).gather(1, index).view_as(one)


def tell(s: State, what: int, about: Tensor) -> None:
    """`about` is `[worlds, people, others]`. Only one of the others is told."""
    s.deeds[:, what] = torch.where(about.any(2), about.long().argmax(2) + 1, 0)


def _pairs(values: Tensor) -> Tensor:
    return values[:, :, None] == values[:, None]


def _both(which: Tensor) -> Tensor:
    return which[:, :, None] & which[:, None]


def _alive(s: State, who: Tensor) -> Tensor:
    return (who >= 0) & s.alive.gather(1, who.clamp(min=0))


def _set(bond: Tensor, whom: Tensor, value: float, back: bool = False) -> Tensor:
    """Set what each feels for one other, who may be NOBODY, and `back` what that one feels too."""
    there, at = whom >= 0, whom.clamp(min=0)[..., None]
    chosen = torch.zeros_like(bond, dtype=torch.bool).scatter_(2, at, there[..., None])
    return torch.where(chosen | chosen.mT if back else chosen, value, bond)
