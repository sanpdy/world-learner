"""An island where kingdoms rise and fall. Seen from above, like an old map that is alive.

What to find where, and all of it is yours to change:

    world.py      this file: what people see, do and are paid for, and the settings in `make`
    ties.py       families, love, friendship, hate and feuds
    politics.py   rulers: war, peace and alliance, discoveries, loyalty, revolts, conquest
    nature.py     plants, animals, weather, fire and disease
    powers.py     what you can do to the island yourself while you watch it live
    maps.py       how an island is made
    pictures.py   how everything looks
    words.py      names, and how the news is told
    state.py      everything that changes, and the arithmetic that the rules share

People gather food, wood and stone and bring them home to the stock of their kingdom, from which
they also eat. They build houses, which claim the land around them, and plow fields. Each is born
strong, clever, hardy, swift or fierce, as their parents were, and gets better at what they do:
farming, craft, fighting and knowledge. What is studied leads to new techniques for all.

They also grow fond of each other, or cannot stand each other. Couples marry and have children, who
carry on the name of a family. Whoever is killed is avenged, and feuds between families last for
generations, unless two of them fall in love.

Each kingdom has a ruler, whose children inherit the crown. The ruler decides what counts most, how
much is eaten, what is studied, and who is a friend or an enemy. Fierce rulers are rewarded for
conquering, and the others for a kingdom that grows in peace. People who are unhappy with it may
break away.

Nobody tells them how. All people share one policy and all rulers another, and each chooses for
itself from what it knows. Both learn at the same time.

Many islands run at once. Every tensor starts with the dimension `worlds`, and then has the squares
of the map, the places for people or the kingdoms. Write rules for all of them together:
`torch.where(condition, a, b)`, not `if`. Random numbers come from `dice`, never from `torch.rand`,
so that everything can be repeated.
"""

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, NamedTuple, cast

import torch
from torch import Tensor
from torch.nn import functional as F

from worldlearner.core import Between, Discrete, Field, GroupSpec, Tensors
from worldlearner.kit.blocks import newcomers
from worldlearner.kit.ticks import Body, Dice, Happened, TickWorld, Told, best_device
from worldlearner.scene import Kind, Layer, Past, SceneDescription, Tile, Value

from . import maps, nature, pictures, politics, ties, words
from .maps import (
    BARE,
    BEACH,
    BUSH,
    FOREST,
    GRASS,
    GREEN,
    GROUND,
    HALL,
    HOUSE,
    MEADOW,
    NOTHING,
    ORE,
    PATH,
    PLOWED,
    RIPE,
    ROCK,
    RUIN,
    SCHOOL,
    SEA,
    STUMP,
    TOWER,
    TREE,
)
from .nature import TENDED
from .powers import powers
from .state import (
    AGING,
    ALLIANCE,
    BLAST,
    CLEVER,
    CLOUD,
    CRAFT,
    FAR,
    FARMING,
    FIERCE,
    FIGHTING,
    FOOD,
    GROWN,
    HARDY,
    HUNGER,
    IRON,
    KNOWLEDGE,
    LIGHTNING,
    MASONRY,
    MEDICINE,
    METEOR,
    PEACE,
    REACH,
    ROOM,
    SAILING,
    SECOND,
    SHARED,
    STONE,
    STRONG,
    SWIFT,
    THINGS,
    TILLAGE,
    TOOLS,
    WAR,
    WARS,
    WOOD,
    YEAR,
    Land,
    State,
    building,
    sites,
    soil,
    survey,
)

HUNGRY = 1 / 90  # per tick
STORE = 12.0  # how much of each good the hall and every house can keep
LOAD = 3.0  # how much a person carries
COSTS = {HOUSE: (0.0, 9.0, 3.0), SCHOOL: (0.0, 10.0, 8.0), TOWER: (0.0, 6.0, 12.0)}
FIELD_COSTS = 1.0  # wood
TRODDEN = 12.0  # so many steps lately make a path
HIT = 0.12  # health per tick, shared by all who are hit
SIEGE = 0.012  # of a hall per tick and person

# What people can do. The first ones say where to go, one square per tick.
PLACES = ("home", "woods", "berries", "rocks", "game", "harvest", "site", "enemy")
OPTIONS = ("rest", *PLACES, "wander", "gather", "build", "plow", "fight", "study", "visit", "talk")
(REST, HOME, WOODS, BERRIES, ROCKS, GAME, HARVEST, SITE, ENEMY) = range(9)
(WANDER, GATHER, BUILD, PLOW, FIGHT, STUDY, VISIT, TALK) = range(9, 17)
GOODS = ("nothing", "food", "wood", "stone")

PEOPLE_PAID = (
    "brought",
    "built",
    "plowed",
    "learned",
    "children",
    "friends",
    "married",
    "avenged",
    "marched",
    "fought",
    "won",
    "lost",
    "died",
)
RULERS_PAID = ("grew", "power", "land", "discovered", "raided", "won", "lost", "fell")


def make(
    worlds: int,
    kingdoms: Annotated[int, Between(1, 12)] = 4,
    people: Annotated[int, Between(24, 2000)] = 240,
    animals: Annotated[int, Between(0, 200)] = 28,
    columns: Annotated[int, Between(32, 320)] = 96,
    rows: Annotated[int, Between(32, 320)] = 60,
    minutes: Annotated[float, Between(0.1, 120)] = 5.0,
    growth: Annotated[float, Between(0, 10)] = 1.0,
    war: bool = True,
    disasters: bool = True,
    feuds: bool = True,
    device: Literal["auto", "cpu", "cuda"] = "auto",
) -> "Realm":
    """Everything after `worlds` appears as a setting in the Studio.

    At most `people` live on the island at once. It starts with some `kingdoms`, and there can be
    twice as many. `growth` is how fast plants regrow.
    """
    laws = (True, True, war, disasters, feuds)
    size = (rows, columns)
    return Realm(worlds, kingdoms, people, animals, size, minutes, growth, laws, device)


class Known(NamedTuple):
    """What follows from the state, and is needed more than once."""

    far: Tensor
    """`[worlds, people, places]`"""
    can: Tensor
    around: Tensor
    """`[worlds, people, 3]`: how many friends, enemies and wolves are beside each."""
    realm: Tensor
    """`[worlds, kingdoms, 13]`"""
    company: ties.Company
    dearest: Tensor
    way: Tensor
    """`[worlds, people]`: how far it is to the dearest."""


class Realm(TickWorld[State]):
    known: Known

    def __init__(
        self,
        worlds: int,
        kingdoms: int,
        people: int,
        animals: int,
        shape: tuple[int, int],
        minutes: float,
        growth: float,
        laws: tuple[bool, ...],
        device: str,
    ) -> None:
        most = min(max(4, 2 * kingdoms), len(pictures.KINGDOMS))
        if people < 12 * kingdoms:
            raise ValueError(f"{kingdoms} kingdoms need places for {12 * kingdoms} people")
        self.begin, self.animals, self.growth, self.laws = kingdoms, animals, growth, laws
        person = GroupSpec(
            slots=people,
            observation={
                "self": Field(
                    (10,),
                    meaning="food, health, what I carry (3), whether I am at home, age, whether I "
                    "am grown, sickness, loyalty",
                ),
                "gifts": Field((5,), low=0, high=1, meaning="strong, clever, hardy, swift, fierce"),
                "skills": Field((4,), low=0, high=1, meaning="farming, craft, fighting, knowledge"),
                "near": Field((len(PLACES),), low=0, high=1, meaning="how close each place is"),
                "realm": Field(
                    (13,),
                    meaning="food, wood and stone for each of us, how full our houses are, how "
                    "many we are, fields for each of us, the largest enemy's size, the state of "
                    "our hall, what the next building lacks, loyalty, insight, schools, towers",
                ),
                "techniques": Field((6,), low=0, high=1, meaning=", ".join(words.TECHNIQUES)),
                "wanted": Field((4,), low=0, high=1, meaning=", ".join(words.FOCUS)),
                "around": Field((3,), low=0, high=1, meaning="friends, enemies and wolves near me"),
                "ties": Field(
                    (8,),
                    low=0,
                    high=1,
                    meaning="how well I am loved, whether I am married, whether somebody here "
                    "could marry me, children, how close my dearest is, who I hate near me, my "
                    "family's part of the kingdom, whether it rules",
                ),
                "legal": Field((len(OPTIONS),), low=0, high=1, meaning="what I can do here"),
            },
            action={"do": Discrete(OPTIONS)},
            reward_terms=PEOPLE_PAID,
        )
        ruler = GroupSpec(
            slots=most,
            observation={
                "realm": Field((13,), meaning="as people see it"),
                "techniques": Field((6,), low=0, high=1, meaning=", ".join(words.TECHNIQUES)),
                "possible": Field((6,), low=0, high=1, meaning="what can be studied next"),
                "now": Field((7,), low=0, high=1, meaning="what I want (4) and the rations (3)"),
                "gifts": Field((5,), low=0, high=1, meaning="strong, clever, hardy, swift, fierce"),
                "others": Field(
                    (politics.RIVALS, 10),
                    meaning="the nearest kingdoms: whether there is one, how close, its size and "
                    "strength next to mine, peace, alliance or war, for how long, the same folk, a "
                    "feud between our families",
                ),
            },
            action={
                **{name: Discrete(words.STANCES) for name in ("nearest", "second", "third")},
                "focus": Discrete(words.FOCUS),
                "rations": Discrete(words.RATIONS),
                "study": Discrete(words.TECHNIQUES),
            },
            reward_terms=RULERS_PAID,
        )
        # These worlds are large, so a GPU pays off for a few of them.
        chosen = best_device(device, 16 * worlds)
        self.land = Land(worlds, shape, people, most, torch.device(chosen))
        super().__init__(
            worlds,
            {"person": person, "ruler": ruler},
            _scene(shape, most),
            max_ticks=round(minutes * 60 * SECOND),
            device=chosen,
            scripted={"settler": self.settler},
            powers=powers(self.land),
        )
        # What is left of a thing after it was gathered, and what it gives.
        after = {TREE: STUMP, BUSH: BARE, ROCK: ROCK, ORE: ORE, RIPE: PLOWED}
        gives = {TREE: WOOD + 1, BUSH: FOOD + 1, RIPE: FOOD + 1, ROCK: STONE + 1, ORE: STONE + 1}
        here = self.land.device
        self.after = torch.tensor([after.get(i, 0) for i in range(THINGS)], device=here)
        self.gives = torch.tensor([gives.get(i, 0) for i in range(THINGS)], device=here)
        costs = [COSTS.get(i, (0.0, 0.0, 0.0)) for i in range(THINGS)]
        self.costs = torch.tensor(costs, device=here)
        self.enough = torch.tensor([2.0, 1.0, 0.4], device=here)

    # How it begins

    def start(self, dice: Dice) -> State:
        land, w, here = self.land, self.num_worlds, self.device
        k, n, p = land.kingdoms, land.squares, land.people
        ground = maps.island(dice, land.shape, here)
        thing = maps.plants(dice, ground, land.shape)

        # The first halls, where there is much good land around and no other hall.
        good = ((ground == GRASS) | (ground == MEADOW) | (ground == FOREST)).float()
        value = F.avg_pool2d(land.map(good)[:, None], 11, 1, 5).flatten(1)
        value = value + 0.35 * dice.uniform(0, 1, n) - 9 * (good == 0)
        seat = torch.zeros(w, k, dtype=torch.int64, device=here)
        for number in range(self.begin):
            seat[:, number] = value.argmax(1)
            apart = (n / self.begin) ** 0.5 * 0.7
            value = value - 4 * (1 - land.around(seat[:, number]) / apart).clamp(min=0)
        far = land.around(seat[:, : self.begin])  # [worlds, kingdoms, squares]
        close = (far <= REACH + 1).long()
        owner = torch.where(close.any(1) & (ground >= BEACH), close.argmax(1) + 1, 0)
        thing = torch.where((far <= 1).any(1), NOTHING, thing)
        thing = torch.where((far == 0).any(1), HALL, thing)

        # Islands begin at different moments of their history, so all of it is there to learn.
        side = (land.slots % self.begin).expand(w, -1)
        most = max(8, p // self.begin // 2)
        first = 6 + (dice.uniform(0, 1, self.begin) ** 2 * (most - 6)).long()
        alive = land.slots // self.begin < first.gather(1, side)
        folk = (dice.whole(4, 1) + side) % 4
        gifts = dice.uniform(0.1, 0.8, p, 5) + 0.2 * F.one_hot(_GIFT.to(here)[folk], 5)
        lifespan = (dice.uniform(38, 75, p) * (0.8 + 0.4 * gifts[..., HARDY]) * YEAR).long()
        age = (dice.uniform(0.2, 0.7, p) * lifespan).long()
        fresh, none = torch.zeros(w, p, device=here), torch.zeros(w, k, device=here)
        there = torch.arange(k, device=here) < self.begin
        size = F.pad(first, (0, k - self.begin)).float()
        ripe = (size / 60).clamp(max=1)[..., None]
        begun = size[..., None] / 6 * torch.tensor([10.0, 14.0, 5.0], device=here)
        knows = dice.uniform(0, 1, k, 6) < 0.6 * ripe
        for later, earlier in politics.NEEDS.items():
            knows[..., later] &= knows[..., earlier]
        luck = dice.uniform(0, 1, self.animals)
        wild = (soil(ground) & (owner == 0)).float() + 1e-3
        beast_at = _draw(wild, dice.uniform(0, 1, self.animals))
        s = State(
            clock=torch.zeros(w, dtype=torch.int64, device=here),
            law=torch.tensor(self.laws, device=here).expand(w, -1).clone(),
            ground=ground,
            thing=thing,
            owner=owner,
            fire=torch.zeros_like(thing),
            worn=torch.zeros(w, n, device=here),
            near=torch.full((w, SHARED + 4 * k, *land.shape), FAR, dtype=torch.uint8, device=here),
            alive=alive,
            empty=~alive,
            at=seat.gather(1, side),
            side=side + 1,
            fed=dice.uniform(0.5, 1, p),
            health=fresh + 1,
            load=fresh.long(),
            amount=fresh,
            age=age,
            lifespan=lifespan,
            gifts=gifts,
            skills=dice.uniform(0, 0.8, p, 4) * (age / lifespan)[..., None],
            folk=folk,
            name=dice.whole(len(words.NAMES), p),
            loyalty=dice.uniform(0.5, 0.9, p),
            sick=fresh.long(),
            doing=fresh.long(),
            family=fresh.long(),
            spouse=fresh.long(),
            parents=torch.full((w, p, 2), ties.NOBODY, device=here),
            bond=torch.zeros(w, p, p, device=here),
            joy=fresh,
            mood=fresh.long(),
            deeds=torch.zeros(w, len(words.DEEDS), p, dtype=torch.int64, device=here),
            feud=torch.zeros(w, ties.FAMILIES, ties.FAMILIES, device=here),
            feuding=torch.zeros(w, ties.FAMILIES, ties.FAMILIES, dtype=torch.bool, device=here),
            saga=torch.zeros(w, len(words.SAGAS), ties.FAMILIES, dtype=torch.int64, device=here),
            hall=torch.where(there, 1.0, -1.0).expand(w, -1).clone(),
            vacant=(~there).expand(w, -1).clone(),
            seat=seat,
            title=(dice.whole(len(words.TITLES), 1) + 7 * torch.arange(k, device=here))
            % len(words.TITLES),
            king=torch.zeros_like(seat),
            house=torch.zeros_like(seat),
            stock=begun * there[:, None],
            knows=knows & there[:, None],
            insight=none,
            studies=none.long(),
            focus=none.long(),
            rations=none.long() + 1,
            wish=torch.zeros(w, k, k, dtype=torch.int64, device=here),
            relation=torch.zeros(w, k, k, dtype=torch.int64, device=here),
            since=torch.zeros(w, k, k, dtype=torch.int64, device=here),
            news=torch.zeros(w, len(words.NEWS), k, dtype=torch.int64, device=here),
            beast=torch.where(luck < 0.7, 0.8, -1.0),
            beast_at=beast_at,
            beast_born=torch.zeros_like(beast_at),
            sky=torch.zeros(w, 6, dtype=torch.int64, device=here),
            sky_at=torch.zeros(w, 6, dtype=torch.int64, device=here),
            sky_left=torch.zeros(w, 6, dtype=torch.int64, device=here),
            sky_size=torch.zeros(w, 6, dtype=torch.int64, device=here),
        )
        self._settle(s, size, dice)
        ties.begin(land, s, self.begin, dice)
        s.joy = ties.belonging(s)
        politics.crown(land, s, silent=True)
        survey(land, s, 16)
        return s

    def _settle(self, s: State, people: Tensor, dice: Dice) -> None:
        """Give villages that start larger the houses and fields that they need."""
        land = self.land
        for _ in range(8):
            lacking = (land.tally(s)[..., HOUSE] + 1) * ROOM < people
            spot = dice.uniform(0, 1, land.squares) * sites(land, s)[0]
            value, where = (spot[:, None] * (s.owner[:, None] == land.sides[:, None])).max(2)
            self._claim(s, where, lacking & (value > 0), torch.full_like(where, HOUSE))
        fields = (s.thing == NOTHING) & soil(s.ground) & (s.owner > 0)
        share = F.pad((people / 45).clamp(max=0.6), (1, 0)).gather(1, s.owner)
        chosen = fields & (dice.uniform(0, 1, land.squares) < share)
        s.thing = torch.where(chosen, PLOWED + dice.whole(3, land.squares), s.thing)

    def _claim(self, s: State, where: Tensor, really: Tensor, what: Tensor) -> None:
        """Put up a building for each kingdom that `really` does, and claim the free land around."""
        land = self.land
        far = land.around(where).masked_fill(~really[..., None], FAR)
        # Where two of them build on one square or claim it, the first one gets it.
        turn = (land.kingdoms + 1 - land.sides).to(torch.int16)[:, None]
        built = ((far == 0) * turn).amax(1).long()
        kind = what.gather(1, (land.kingdoms - built).clamp(max=land.kingdoms - 1))
        s.thing = torch.where(built > 0, kind, s.thing)
        close = ((far <= REACH) * turn).amax(1).long()
        free = (s.owner == 0) & (s.ground >= BEACH) & (close > 0)
        s.owner = torch.where(free, land.kingdoms + 1 - close, s.owner)

    # The rules

    def tick(self, s: State, act: Mapping[str, Tensors], dice: Dice) -> Happened:
        land, every = self.land, self.land.every
        s.news, s.deeds = torch.zeros_like(s.news), torch.zeros_like(s.deeds)
        before, joy = s.alive, s.joy
        s.empty, s.vacant = ~s.alive, s.hall <= 0
        there = s.hall > 0
        politics.rule(land, s, act["ruler"])
        s.clock = s.clock + 1
        do = act["person"]["do"].where(s.alive, REST)
        s.doing = do
        size = land.sum(s, s.alive).clamp(min=1)
        part = land.sum(s, s.alive) / total(s)
        have = land.tally(s)
        houses, room = have[..., HOUSE], ROOM + 2 * s.knows[..., MASONRY]
        fields = have[..., PLOWED] + have[..., GREEN] + have[..., RIPE]
        owned = have.sum(2)
        crowded = size > 0.7 * room * (houses + 1)
        short = fields < TENDED * size
        plan = self._plan(s, have, size, crowded)
        s.skills = s.skills.clone()

        front = self._distances(s, s.at)[..., PLACES.index("enemy")]
        self._walk(s, do, dice)
        ahead = self._distances(s, s.at)[..., PLACES.index("enemy")]
        marched = (front - ahead) * ((front < FAR) & (ahead < FAR) & (s.age >= GROWN))

        # Gathering. If two want the same thing, one of them gets it.
        under = s.thing.gather(1, s.at)
        strong, clever = s.gifts[..., STRONG], s.gifts[..., CLEVER]
        farming, craft = s.skills[..., FARMING], s.skills[..., CRAFT]
        able = LOAD * (0.7 + 0.6 * strong) * torch.where(s.age >= GROWN, 1.0, 0.5)
        found = self.gives[under]
        ours = (under != RIPE) | (s.owner.gather(1, s.at) == s.side)
        takes = land.first(s.at, (do == GATHER) & (found > 0) & ours, land.squares)
        crop, hard = under == RIPE, found > FOOD + 1
        tools, tillage = land.of(s, s.knows[..., TOOLS]), land.of(s, s.knows[..., TILLAGE])
        better = torch.where(hard, (0.8 + 0.7 * craft) * (1 + 0.4 * tools), 1.0)
        better = torch.where(crop, (0.8 + 0.7 * farming) * (1 + 0.5 * tillage), better)
        better = better * torch.where(under == ORE, 1.6, 1.0)
        s.load = torch.where(takes, found, s.load)
        s.amount = torch.where(takes, able * better, s.amount)
        luck = dice.uniform(0, 1, land.people)
        used = ((under == ROCK) | (under == ORE)) & (luck < 0.04)
        land.put(s, s.at, takes, torch.where(used, NOTHING, self.after[under]))
        self._hunt(s, (do == GATHER) & (found == 0) & (s.load == 0), able)

        # Whoever comes home hands over what they carry. The less there is, the more it is worth,
        # and wood and stone count only if there is a use for them. Rulers say what counts most.
        home = self._distances(s, s.at)[..., 0] <= 1
        gives = s.alive & home & (s.load > 0) & (do != GATHER)
        brought = F.one_hot(s.load, 4)[..., 1:] * (s.amount * gives)[..., None]
        builds_more = crowded | (plan != HOUSE)
        needs = [torch.ones_like(crowded), builds_more | short, builds_more]
        use = 0.1 + 0.9 * torch.stack(needs, 2).float()
        worth = use / (1 + s.stock / (size[..., None] * self.enough))
        wants = 0.85 + 0.75 * F.one_hot(s.focus, 4)  # food, building, knowledge, war
        worth = worth * wants[..., [0, 1, 1]]
        paid = (brought / LOAD * worth[every, s.side - 1]).sum(2)
        gained = torch.stack([land.sum(s, brought[..., i]) for i in range(3)], 2)
        s.stock = torch.minimum(s.stock + gained, STORE * (houses + 1)[..., None])
        s.load = s.load.masked_fill(gives, 0)

        # Building and plowing, one of each per kingdom and tick. It pays if it was needed.
        side = s.side - 1
        cost = self.costs[plan]
        needed = builds_more.gather(1, side)
        free, coast = sites(land, s)
        mine = s.owner.gather(1, s.at) == s.side
        sails = land.of(s, s.knows[..., SAILING])
        fits = (mine & free.gather(1, s.at)) | (sails & coast.gather(1, s.at))
        pays = land.of(s, builds_more & (s.stock >= cost).all(2))
        builds = land.first(side, (do == BUILD) & fits & pays, land.kingdoms)
        fertile = soil(s.ground).gather(1, s.at) & ((under == NOTHING) | (under == STUMP))
        wood = land.of(s, s.stock[..., WOOD]) >= FIELD_COSTS
        plows = land.first(side, (do == PLOW) & mine & fertile & wood, land.kingdoms)
        spot = torch.zeros_like(s.seat).scatter_add_(1, side, s.at * builds)
        self._claim(s, spot, land.sum(s, builds) > 0, plan)
        land.put(s, s.at, plows & ~builds, torch.full_like(under, PLOWED))
        s.stock = s.stock - land.sum(s, builds * (1 - 0.3 * craft))[..., None] * cost
        s.stock[..., WOOD] -= land.sum(s, plows) * FIELD_COSTS
        s.stock = s.stock.clamp(min=0)  # both may have counted on the same wood

        # Studying. The more do it, the less each of them finds.
        studies = s.alive & (do == STUDY) & home & (s.age >= GROWN)
        students = land.sum(s, studies)
        school = 1 + 0.5 * have[..., SCHOOL].clamp(max=4)
        thinks = studies * (0.5 + clever) * (0.5 + s.skills[..., KNOWLEDGE])
        alone = 1 / (1 + students / (0.12 * size))
        politics_found = politics.discover(land, s, 0.05 * land.sum(s, thinks) * alone * school)
        # What is left to find out makes it worth the time.
        left = 1.1 - s.knows.float().mean(2)
        learned = 0.06 * thinks * land.of(s, alone * wants[..., 2] * left)
        learned = learned + 0.5 * land.of(s, politics_found)

        # War, wolves, fire, falling rocks and disease.
        company = ties.meet(land, s)
        dealt, avenged, blows = self._fight(s, do == FIGHT, company)
        hurt = blows.sum(1)
        force, struck, raids = self._siege(s, (do == FIGHT) & (dealt + avenged == 0), have, dice)
        hurt = hurt + struck + nature.weather(land, s, dice) + nature.burn(land, s, dice)
        hurt = hurt + nature.roam(land, s, self.growth, dice)
        hurt = hurt + nature.sicken(land, s, company.close, dice)
        wet = (s.ground.gather(1, s.at) <= SEA) & ~sails
        hurt = hurt * (1.25 - 0.5 * s.gifts[..., HARDY]) + 0.05 * wet

        self._practise(s, FARMING, 0.05 * (takes & crop) + 0.05 * plows)
        self._practise(s, CRAFT, 0.05 * (takes & hard) + 0.15 * builds)
        self._practise(s, FIGHTING, 0.02 * (dealt + avenged > 0))
        self._practise(s, KNOWLEDGE, 0.006 * studies)

        weds = ties.mingle(land, s, do == TALK, company, dice)
        self._eat(s, mine, hurt, dice)
        s.age = s.age + 1
        killed = s.alive & (s.health <= 0)
        old = s.alive & (s.age > s.lifespan) & s.law[:, AGING, None]
        dead = land.sum(s, killed | old)
        s.alive = s.alive & ~killed & ~old
        born = self._birth(s, houses, room, dice)

        fallen, won = politics.conquer(land, s, force)
        politics.abandon(land, s)
        politics.please(land, s)
        politics.crown(land, s)
        split = politics.rebel(land, s, dice)
        ties.mourn(land, s, before, blows)
        s.joy = ties.belonging(s)
        nature.neglect(land, s, fields / size, room * houses / size, dice)
        nature.grow(land, s, self.growth, dice)
        survey(land, s)

        lost = land.of(s, there & split) | (land.of(s, s.hall) <= 0)
        gone = there & (s.hall <= 0)
        gains = (land.tally(s).sum(2) - owned).clamp(-60, 60) * (there & ~gone)
        # Fierce people enjoy a war, and fierce rulers want what others have. The rest do not.
        wild = s.gifts[..., FIERCE]
        eager = wild.gather(1, s.king)
        return Happened(
            reward={
                "person": {
                    "brought": paid,
                    "built": 2.0 * (builds & needed) * land.of(s, wants[..., 1]),
                    "plowed": 0.4 * (plows & short.gather(1, side)),
                    "learned": learned,
                    # Everybody is glad of every child, and the more so the fewer they are.
                    "children": 2.0 * land.of(s, born / size),
                    # To be loved is worth something, and to lose somebody costs as much.
                    "friends": 2.0 * (s.joy - joy) * before,
                    "married": 1.0 * weds,
                    "avenged": 0.6 * wild * avenged,
                    "fought": (0.4 + 2.4 * wild)
                    * (dealt + 0.1 * raids)
                    * land.of(s, wants[..., 3]),
                    # Whoever goes to war is paid for the way there, and charged for the way back.
                    "marched": 0.1 * wild * marched,
                    "won": (1 + 6 * wild) * land.of(s, won),
                    "lost": -2.0 * lost,
                    "died": -1.0 * killed,
                },
                "ruler": {
                    "grew": 0.1 * (1.5 - eager) * (born - dead),
                    # To be more than the others counts too, and that is what wars are about.
                    "power": 24.0 * eager * (land.sum(s, s.alive) / total(s) - part) * there,
                    "land": 0.015 * gains,
                    "discovered": 0.7 * politics_found,
                    "raided": 0.5 * eager * land.sum(s, raids) / size,
                    "won": 12.0 * eager * won,
                    "lost": -2.0 * split,
                    "fell": -5.0 * (gone | fallen),
                },
            },
            over=torch.zeros(self.num_worlds, dtype=torch.bool, device=self.device),
            events={"person": {"built": builds, "killed": killed}},
        )

    def _plan(self, s: State, have: Tensor, size: Tensor, crowded: Tensor) -> Tensor:
        """`[worlds, kingdoms]`: what each kingdom builds next."""
        ready = s.knows[..., MASONRY] & ~crowded
        war = (s.relation == WAR).any(2) | (s.focus == 3)
        tower = ready & war & (have[..., TOWER] < size / 18)
        school = ready & (have[..., SCHOOL] < size / 25)
        return torch.where(tower, TOWER, torch.where(school, SCHOOL, HOUSE))

    def _walk(self, s: State, do: Tensor, dice: Dice) -> None:
        """To a neighbouring square that is nearer to the goal, or anywhere."""
        land, before = self.land, s.at
        steps = land.beside(s.at)  # [worlds, people, 4]
        ground = s.ground[land.every[..., None], steps]
        sails = land.of(s, s.knows[..., SAILING])[..., None]
        blocked = (ground >= maps.MOUNTAIN) | ((ground <= SEA) & ~sails)
        blocked = blocked | (steps == s.at[..., None])
        goal = (do - HOME).clamp(0, len(PLACES) - 1)
        which = self._maps(s).gather(2, goal[..., None]).expand(-1, -1, 4)
        far = s.near.flatten(2)[land.every[..., None], which, steps].float()
        far = torch.where((do == WANDER)[..., None], 0, far)
        # To somebody else it is as the crow flies.
        friend = s.at.gather(1, self.known.dearest.clamp(min=0))[..., None]
        x, y = steps % land.columns, torch.div(steps, land.columns, rounding_mode="floor")
        u, v = friend % land.columns, torch.div(friend, land.columns, rounding_mode="floor")
        far = torch.where((do == VISIT)[..., None], (x - u).abs() + (y - v).abs(), far)
        luck = dice.uniform(0, 0.9, land.people, 5)
        chosen = (far + luck[..., :4] + 1000 * blocked).argmin(2, keepdim=True)
        fast = 0.65 + 0.4 * s.gifts[..., SWIFT] - 0.25 * (s.sick > 0)
        fast = fast + 0.3 * (s.worn.gather(1, s.at) > TRODDEN)
        walks = ((do >= HOME) & (do <= WANDER)) | (do == VISIT)
        walks = walks & ~blocked.gather(2, chosen)[..., 0]
        walks = walks & (luck[..., 4] < 0.9 * fast) & s.alive
        s.at = torch.where(walks, steps.gather(2, chosen)[..., 0], before)
        s.worn = s.worn.scatter_add(1, s.at, walks.float())

    def _hunt(self, s: State, wants: Tensor, able: Tensor) -> None:
        """Take the nearest deer beside each hunter. One hunter gets it."""
        land, count = self.land, self.animals
        if not count:
            return
        deer = torch.arange(count, device=self.device) < nature.deer_places(count)
        far = land.steps(s.at[:, :, None], s.beast_at[:, None])
        far = far.masked_fill(~(deer & (s.beast >= 0))[:, None], FAR)
        near, which = far.min(2)
        gets = land.first(which, wants & (near <= 1), count)
        taken = torch.zeros_like(s.beast_at).scatter_add_(1, which, gets.long()) > 0
        s.beast = s.beast.masked_fill(taken, -1)
        s.load = s.load.masked_fill(gets, FOOD + 1)
        s.amount = torch.where(gets, 1.8 * able * (0.7 + 0.6 * s.gifts[..., SWIFT]), s.amount)

    def _practise(self, s: State, skill: int, much: Tensor) -> None:
        """Whoever does something gets better at it, and clever people faster."""
        now = s.skills[..., skill]
        pace = much * (0.5 + s.gifts[..., CLEVER])
        s.skills[..., skill] = now + pace * (1 - now)

    def _strength(self, s: State) -> Tensor:
        """How hard each person hits. 1 is usual."""
        king = s.gifts[..., STRONG].gather(1, s.king)
        arms = (1 + 0.5 * s.knows[..., IRON]) * (0.9 + 0.2 * king)
        trained = 0.7 + 0.8 * s.skills[..., FIGHTING]
        return (0.6 + 0.8 * s.gifts[..., STRONG]) * trained * self.land.of(s, arms)

    def _fight(
        self, s: State, fights: Tensor, company: ties.Company
    ) -> tuple[Tensor, Tensor, Tensor]:
        """How much each person hurt enemies, and those they hate for themselves.

        And `[worlds, people, people]`: how hard the first hit the second.
        """
        land = self.land
        force = HIT * self._strength(s)
        foes = company.foes
        hits = company.close & (foes | company.hates) & fights[:, :, None]
        count = hits.sum(2)
        blows = hits * (force / count.clamp(min=1))[..., None]
        dealt = (blows * foes).sum(2)
        avenged = blows.sum(2) - dealt
        if self.animals:
            slots = torch.arange(self.animals, device=self.device)
            wolves = (slots >= nature.deer_places(self.animals)) & (s.beast >= 0)
            near = land.steps(s.at[:, :, None], s.beast_at[:, None]) <= 1
            hit = near & wolves[:, None] & (fights & (count == 0))[..., None]
            s.beast = torch.where(hit.sum(1) >= 1, s.beast - 0.5, s.beast)
            s.beast = torch.where(wolves & (s.beast < 0), -1, s.beast)
            dealt = dealt + 0.3 * force * hit.any(2)
        return dealt, avenged, blows

    def _siege(
        self, s: State, free: Tensor, have: Tensor, dice: Dice
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Burn down the buildings of enemies. Returns how hard each hall was hit by each kingdom,
        how much their towers hurt whoever comes, and who burns or hits a building."""
        land, k = self.land, self.land.kingdoms
        whose, under = s.owner.gather(1, s.at), s.thing.gather(1, s.at)
        enters = s.alive & land.at_war(s)[land.every, whose, s.side]
        there = free & enters
        torch_ = there & building(under) & (under != HALL)
        lit = torch_ & (dice.uniform(0, 1, land.people) < 0.12)
        flames = torch.zeros_like(s.thing).scatter_add_(1, s.at, lit.long()) > 0
        nature.ignite(s, flames)
        at_hall = there & (under == HALL)
        force = torch.zeros(self.num_worlds, (k + 1) ** 2, device=self.device)
        force = force.scatter_add_(1, whose * (k + 1) + s.side, at_hall * self._strength(s))
        force = force.view(-1, k + 1, k + 1)[:, 1:, 1:]
        heals = 0.004 + 0.004 * s.knows[..., MASONRY]
        s.hall = torch.where(s.hall > 0, (s.hall + heals).clamp(max=1) - SIEGE * force.sum(2), -1)
        s.hall = torch.where((s.hall <= 0) & (force.sum(2) == 0), -1, s.hall)
        count = torch.zeros(self.num_worlds, k + 1, device=self.device)
        count = count.scatter_add_(1, whose, enters.float()).clamp(min=1)
        shots = 0.06 * F.pad(have[..., TOWER], (1, 0)) / count
        return force, enters * shots.gather(1, whose).clamp(max=0.06), torch_ | at_hall

    def _eat(self, s: State, mine: Tensor, hurt: Tensor, dice: Dice) -> None:
        land, side = self.land, s.side - 1
        hunger = s.law[:, HUNGER, None]
        ration = s.rations.float() - 1  # -1 for lean, 0 and 1 for plenty
        s.fed = s.fed - HUNGRY * (1.15 - 0.3 * s.gifts[..., HARDY]) * hunger
        friend = s.relation[land.every, side, (s.owner.gather(1, s.at) - 1).clamp(min=0)]
        friend = (friend == ALLIANCE) & (s.owner.gather(1, s.at) > 0)
        asks = s.alive & (mine | friend) & (s.fed < 0.5 + 0.12 * land.of(s, ration))
        meal = 1 + 0.3 * ration
        served = s.stock[..., FOOD] / (land.sum(s, asks) * meal).clamp(min=1e-6)
        eats = asks & (dice.uniform(0, 1, land.people) < served.gather(1, side))
        s.stock[..., FOOD] = (s.stock[..., FOOD] - land.sum(s, eats) * meal).clamp(min=0)
        snack = s.alive & ~eats & (s.load == FOOD + 1) & (s.fed < 0.25)
        s.load = s.load.masked_fill(snack, 0)
        s.fed = (s.fed + 0.5 * (eats | snack)).clamp(0, 1)
        heals = 0.01 + 0.008 * land.of(s, s.knows[..., MEDICINE]) + 0.004 * land.of(s, ration)
        heals = heals * (s.sick <= 0)
        s.health = (s.health + torch.where(s.fed > 0, heals, -0.03) - hurt).clamp(max=1)

    def _birth(self, s: State, houses: Tensor, room: Tensor, dice: Dice) -> Tensor:
        """A child for each kingdom that has room and food for one, beside one of its people.

        Returns how many were born in each.
        """
        land, p = self.land, self.land.people
        size = land.sum(s, s.alive)
        plenty = s.stock[..., FOOD] > 3 + 0.3 * size
        born = plenty & (size > 0) & (size < (houses + 1) * room) & (s.hall > 0)
        # It takes two, or sometimes one.
        married, grown = s.spouse != ties.NOBODY, s.age >= GROWN
        couples = land.sum(s, married) / 2 + 0.05 * land.sum(s, grown)
        pace = 0.02 * couples.clamp(max=7) * (1 + 0.25 * (s.rations - 1))
        born = born & (dice.uniform(0, 1, land.kingdoms) < pace)
        new, side = newcomers(born, ~s.alive & s.empty)
        side = side + 1
        ours = (s.side[:, None] == land.sides[:, None]) & s.alive[:, None]
        likely = torch.where(grown, torch.where(married, 1, 0.05), 0.001)
        likely = likely / (1 + ties.children(land, s))
        luck = dice.uniform(0.01, 1, p) * likely
        one = (luck[:, None] * ours).argmax(2)[land.every, side - 1]
        two = s.spouse.gather(1, one)
        other = torch.where(two >= 0, two, one)
        mix = dice.uniform(0, 1, p, 5)
        gifts = torch.lerp(s.gifts[land.every, one], s.gifts[land.every, other], mix)
        gifts = (gifts + dice.uniform(-0.15, 0.16, p, 5)).clamp(0, 1)
        taught = 0.2 * torch.maximum(s.skills[land.every, one], s.skills[land.every, other])
        s.gifts = torch.where(new[..., None], gifts, s.gifts)
        s.skills = torch.where(new[..., None], taught, s.skills)
        s.folk = torch.where(new, s.folk.gather(1, one), s.folk)
        # Not that of a parent, or of a brother or sister.
        name, count = dice.whole(len(words.NAMES), p), len(words.NAMES)
        taken = (name == s.name.gather(1, one)) | (name == s.name.gather(1, other))
        siblings = (s.parents[:, None] == one[..., None, None]).any(3) & s.alive[:, None]
        taken = taken | (siblings & (s.name[:, None] == name[..., None])).any(2)
        s.name = torch.where(new, torch.where(taken, (name + 1 + land.slots) % count, name), s.name)
        s.at = torch.where(new, s.at.gather(1, one), s.at)
        s.loyalty = torch.where(new, s.loyalty.gather(1, one).clamp(min=0.4), s.loyalty)
        s.side = torch.where(new, side, s.side)
        s.fed, s.health = torch.where(new, 0.8, s.fed), torch.where(new, 1.0, s.health)
        s.load, s.age = s.load.masked_fill(new, 0), s.age.masked_fill(new, 0)
        s.sick, s.doing = s.sick.masked_fill(new, 0), s.doing.masked_fill(new, 0)
        years = dice.uniform(38, 75, p) * (0.8 + 0.4 * gifts[..., HARDY])
        years = years * (1 + 0.15 * s.knows[..., MEDICINE][land.every, side - 1])
        s.lifespan = torch.where(new, (years * YEAR).long(), s.lifespan)
        s.alive = s.alive | new
        ties.born(land, s, new, one, two)
        born_to = torch.zeros_like(size).scatter_add_(1, side - 1, new.float())
        s.stock[..., FOOD] = (s.stock[..., FOOD] - 2 * born_to).clamp(min=0)
        return born_to

    # What people know and can do

    def _maps(self, s: State) -> Tensor:
        """`[worlds, people, places]`: which map says how far it is to each of PLACES."""
        k, side = self.land.kingdoms, s.side - 1
        shared = [torch.full_like(side, i) for i in range(SHARED)]
        return torch.stack([SHARED + side, *shared, *(SHARED + i * k + side for i in (1, 2, 3))], 2)

    def _distances(self, s: State, at: Tensor) -> Tensor:
        """`[worlds, people, places]`: how far it is from a square to each of PLACES."""
        every = self.land.every[..., None]
        return s.near.flatten(2)[every, self._maps(s), at[..., None]].long()

    def present(self, s: State) -> Mapping[str, Tensor]:
        return {"person": s.alive, "ruler": s.hall > 0}

    def acting(self, s: State) -> Mapping[str, Tensor]:
        """Rulers take their time to decide."""
        turn = (s.clock % politics.TURN == 0)[:, None]
        return {"ruler": (s.hall > 0) & turn}

    def legal(self, s: State) -> Mapping[str, Tensors]:
        near = politics.rivals(self.land, s)
        war = near.there & s.law[:, WARS, None, None]
        ally = near.there & ~politics.at_feud(s).gather(2, near.who)
        stances = torch.stack([torch.ones_like(war), ally, war], 3)
        return {
            "person": {"do": self.known.can},
            "ruler": {
                "nearest": stances[:, :, 0],
                "second": stances[:, :, 1],
                "third": stances[:, :, 2],
                "study": politics.possible(s),
            },
        }

    def _look(self, s: State) -> Known:
        """Work out what people can know, once for everything that needs it."""
        land = self.land
        far = self._distances(s, s.at)
        company = ties.meet(land, s)
        close = company.close
        friends = (close & (s.side[:, :, None] == s.side[:, None])).sum(2)
        enemies = (close & company.foes).sum(2)
        beasts = land.steps(s.at[:, :, None], s.beast_at[:, None]) <= 1
        beasts = beasts & (s.beast >= 0)[:, None]
        deer = nature.deer_places(self.animals)
        game, wolves = beasts[..., :deer].any(2), beasts[..., deer:].sum(2)
        around = torch.stack([friends, enemies, wolves], 2)
        hated = (close & company.hates).any(2)
        dearest, way = ties.dearest(land, s, company)

        have = land.tally(s)
        size = land.sum(s, s.alive)
        some = size.clamp(min=1)
        room = (ROOM + 2 * s.knows[..., MASONRY]) * (have[..., HOUSE] + 1)
        crowded = size > 0.7 * room
        plan = self._plan(s, have, some, crowded)
        cost, needed = self.costs[plan], crowded | (plan != HOUSE)
        fields = have[..., PLOWED] + have[..., GREEN] + have[..., RIPE]
        enemy = (size[:, None] * (s.relation == WAR)).amax(2)
        lacks = (cost - s.stock).clamp(min=0).sum(2) / cost.sum(2)
        realm = [
            *(s.stock / some[..., None] / 4).clamp(max=1).unbind(2),
            (size / room).clamp(max=1.5) / 1.5,
            (size / 120).clamp(max=1),
            (fields / some / 2).clamp(max=1),
            (enemy / some / 2).clamp(max=1),
            s.hall.clamp(0, 1),
            lacks,
            land.sum(s, s.loyalty) / some,
            (s.insight / politics.price(s)).clamp(max=1),
            (have[..., SCHOOL] / 4).clamp(max=1),
            (have[..., TOWER] / 4).clamp(max=1),
        ]

        under, whose = s.thing.gather(1, s.at), s.owner.gather(1, s.at)
        ours, idle, grown = whose == s.side, s.load == 0, s.age >= GROWN
        sails = land.of(s, s.knows[..., SAILING])
        free, coast = sites(land, s)
        fits = (ours & free.gather(1, s.at)) | (sails & coast.gather(1, s.at))
        earth = soil(s.ground).gather(1, s.at) & ((under == NOTHING) | (under == STUMP))
        goes = (far > 0) & (far < FAR)
        there = land.at_war(s)[land.every, whose, s.side] & building(under)
        always = torch.ones_like(ours)
        can = torch.stack(
            [
                always,
                *goes.unbind(2),
                always,
                idle & (((self.gives[under] > 0) & ((under != RIPE) | ours)) | game),
                grown & fits & land.of(s, needed & (s.stock >= cost).all(2)),
                grown & ours & earth & land.of(s, s.stock[..., WOOD] >= FIELD_COSTS),
                grown & ((enemies > 0) | there | (wolves > 0) | hated),
                grown & (far[..., 0] <= 1),
                (dearest >= 0) & (way > 1),
                company.talks.any(2),
            ],
            2,
        )
        return Known(far, can, around, torch.stack(realm, 2), company, dearest, way)

    def see(self, s: State) -> Mapping[str, Tensors]:
        land = self.land
        self.known = known = self._look(s)
        side = s.side - 1
        own = [
            s.fed,
            s.health.clamp(0, 1),
            *F.one_hot(s.load, 4)[..., 1:].float().unbind(2),
            (s.owner.gather(1, s.at) == s.side).float(),
            (s.age / 1200).clamp(max=1),
            (s.age >= GROWN).float(),
            (s.sick > 0).float(),
            s.loyalty,
        ]
        focus, knows = F.one_hot(s.focus, 4).float(), s.knows.float()
        size = land.sum(s, s.alive).clamp(min=1)
        power = land.sum(s, self._strength(s)).clamp(min=0.1)
        near = politics.rivals(land, s)
        every = land.world[:, None, None]
        folk = s.folk.gather(1, s.king)
        others = torch.stack(
            [
                torch.ones_like(near.far),
                1 / (1 + near.far / 20),
                (size[every, near.who] / size[..., None] / 3).clamp(max=1),
                (power[every, near.who] / power[..., None] / 3).clamp(max=1),
                *F.one_hot(s.relation.gather(2, near.who), 3).float().unbind(3),
                (s.since.gather(2, near.who) / 480).clamp(max=1),
                (folk[every, near.who] == folk[..., None]).float(),
                politics.at_feud(s).gather(2, near.who).float(),
            ],
            3,
        )
        return {
            "person": {
                "self": torch.stack(own, 2),
                "gifts": s.gifts,
                "skills": s.skills,
                "near": (1 - known.far / FAR) ** 2,
                "realm": known.realm[land.every, side],
                "techniques": knows[land.every, side],
                "wanted": focus[land.every, side],
                "around": (known.around / 6).clamp(max=1),
                "ties": self._ties(s, size),
                "legal": known.can.float(),
            },
            "ruler": {
                "realm": known.realm,
                "techniques": knows,
                "possible": politics.possible(s).float(),
                "now": torch.cat([focus, F.one_hot(s.rations, 3).float()], 2),
                "gifts": s.gifts[land.every, s.king],
                "others": others * near.there[..., None],
            },
        }

    def _ties(self, s: State, size: Tensor) -> Tensor:
        """`[worlds, people, 8]`: what people know about those who matter to them."""
        land, known = self.land, self.known.company
        dearest, way = self.known.dearest, self.known.way
        single = s.alive & (s.age >= GROWN) & (s.spouse == ties.NOBODY)
        fond = known.talks & ~known.kin & (s.bond > 0.2) & single[:, None] & single[:, :, None]
        count = torch.zeros(len(s.alive), land.kingdoms * ties.FAMILIES, device=self.device)
        mine = (s.side - 1) * ties.FAMILIES + s.family
        count = count.scatter_add_(1, mine, s.alive.float())
        parts = [
            s.joy,
            s.spouse != ties.NOBODY,
            fond.any(2),
            (ties.children(land, s) / 4).clamp(max=1),
            torch.where(dearest >= 0, (1 - way / 50).clamp(min=0), 0),
            ((known.close & known.hates).sum(2) / 3).clamp(max=1),
            count.gather(1, mine) / land.of(s, size),
            s.family == land.of(s, s.house),
        ]
        return torch.stack([part.float() for part in parts], 2)

    def settler(self, s: State, dice: Dice) -> Mapping[str, Tensors]:
        """Sensible people: they do what their kingdom lacks most, and fight when they are more."""
        land, can = self.land, self.known.can
        realm = self.known.realm[land.every, s.side - 1]
        food, wood, stone, full, size, fields, enemy, _, lacks = realm.unbind(2)[:9]
        slot = land.slots
        do = torch.full_like(s.at, WANDER)

        def prefer(option: int, when: Tensor) -> None:
            nonlocal do
            do = torch.where(when & can[..., option], option, do)

        everybody = torch.ones_like(can[..., 0])
        war = (enemy > 0) & (enemy < 0.6) & (size > 0.1) & (slot % 3 != 0)
        # From the least to the most important.
        prefer(HOME, everybody)
        prefer(WANDER, slot % 4 != 0)
        prefer(STUDY, (slot % 5 == 0) | (s.gifts[..., CLEVER] > 0.7))
        prefer(HOME, (slot % 5 == 0) | (s.gifts[..., CLEVER] > 0.7))
        prefer(STUDY, self.known.far[..., 0] <= 1)
        prefer(WOODS, wood < 0.5)
        prefer(ENEMY, war)
        prefer(ROCKS, (stone < 0.1) & (slot % 3 == 0))
        prefer(WOODS, (wood < 0.3) & (slot % 3 == 1))
        prefer(GAME, (food < 0.3) & (slot % 2 == 0))
        prefer(BERRIES, (food < 0.3) & (slot % 2 == 1))
        prefer(HARVEST, (food < 0.8) & (slot % 3 != 1))
        prefer(PLOW, (fields < 0.6) & (slot % 2 == 0))
        prefer(SITE, ((full > 0.45) | (lacks == 0)) & (slot % 8 == 0))
        prefer(GATHER, do != WANDER)
        prefer(BUILD, everybody)
        # A quarter of the time is for each other, and more for those who are alone.
        company = self.known.company
        alone = (s.spouse == ties.NOBODY) & (s.age >= GROWN)
        turn = (torch.div(s.clock, 24, rounding_mode="floor")[:, None] + slot) % 4
        social = ((turn == 0) | (alone & (turn == 1))) & (food > 0.1)
        prefer(VISIT, social & (self.known.way < 20))
        prefer(TALK, social)
        prefer(HOME, s.load > 0)
        prefer(HOME, s.fed < 0.35)
        # Few settle their own quarrels with their fists.
        quarrel = (company.close & company.hates).any(2) & (self.known.around[..., 1] == 0)
        prefer(FIGHT, ~quarrel | (s.gifts[..., FIERCE] > 0.7))
        return {"person": {"do": do}, "ruler": self._govern(s)}

    def _govern(self, s: State) -> Tensors:
        """Rulers who attack the weak, side with the strong, and want what is missing."""
        near = politics.rivals(self.land, s)
        size = self.land.sum(s, s.alive).clamp(min=1)
        ratio = size[self.land.world[:, None, None], near.who] / size[..., None]
        calm = s.since.gather(2, near.who) > politics.CALM
        bold = 0.4 + 0.7 * s.gifts[..., FIERCE].gather(1, s.king)[..., None]
        now = s.relation.gather(2, near.who) == WAR
        attack = near.there & (size[..., None] > 15) & s.law[:, WARS, None, None]
        attack = attack & ((calm & (ratio < bold)) | (now & (ratio < 0.4 + bold)))
        stance = torch.where(near.there & (ratio > 1.3), ALLIANCE, PEACE)
        stance = torch.where(attack, WAR, stance)
        food, full = self.known.realm[..., 0], self.known.realm[..., 3]
        war = (s.relation == WAR).any(2)
        focus = torch.where(food < 0.4, 0, torch.where(full > 0.45, 1, torch.where(war, 3, 2)))
        rations = torch.where(food < 0.15, 0, torch.where(food > 0.6, 2, 1))
        study = politics.possible(s).long().argmax(2)
        names = ("nearest", "second", "third")
        wishes = dict(zip(names, stance.unbind(2), strict=True))
        return {**wishes, "focus": focus, "rations": rations, "study": study}

    # What there is to draw

    def layers(self, s: State, world: int) -> Sequence[Tensor]:
        ground, thing = s.ground[world], s.thing[world]
        walked = (s.worn[world] > TRODDEN) & soil(ground) & (thing == NOTHING)
        parts = (torch.where(walked, PATH, ground), thing, s.owner[world], s.fire[world] > 0)
        return [self.land.map(part) for part in parts]

    def draw(self, s: State, world: int) -> Sequence[Body]:
        columns = self.land.columns
        war = (s.relation[world] == WAR).any(1)[s.side[world] - 1]
        busy = (s.doing[world] == ENEMY) | (s.doing[world] == FIGHT)
        look = s.folk[world] * 3 + torch.where(war & busy, pictures.ARMED, pictures.WORKER)
        look = torch.where(s.age[world] < GROWN, s.folk[world] * 3 + pictures.CHILD, look)
        look = torch.where(s.ground[world, s.at[world]] <= SEA, pictures.BOAT, look)
        whole = [s.at, s.side, look, s.name, s.title.gather(1, s.side - 1), s.folk]
        whole += [s.age // YEAR, s.doing, s.load, s.sick > 0]
        whole += [s.family, s.spouse, *s.parents.unbind(2), *self._closest(s, world)]
        whole += [ties.children(self.land, s)]
        parts = [s.health.clamp(0, 1), s.fed, s.loyalty, s.joy]
        numbers = torch.stack([v if v is look else v[world] for v in whole], 1).long()
        shares = torch.cat(
            [torch.stack([v[world] for v in parts], 1), s.gifts[world], s.skills[world]], 1
        )
        slots = cast("list[int]", s.alive[world].nonzero()[:, 0].tolist())
        rows = cast("list[list[int]]", numbers.tolist())
        more = cast("list[list[float]]", (shares * 50).round().div(50).tolist())
        bodies: list[Body] = []
        spots: dict[int, tuple[float, float]] = {}
        for slot in slots:
            at, *values = rows[slot]
            # Not all in the middle of a square, so that a crowd looks like one.
            x = at % columns + 0.25 + 0.5 * (slot * 7 % 11) / 10
            y = at // columns + 0.1 + 0.6 * (slot * 5 % 13) / 12
            spots[slot] = (x, y)
            bodies.append(Body("person", slot, x=x, y=y, z=0, values=(*values, *more[slot])))
        bodies += self._crowns(s, world, rows, spots)
        for slot in cast(
            "list[int]", ((s.mood[world] > 0) & s.alive[world]).nonzero()[:, 0].tolist()
        ):
            x, y = spots[slot]
            bodies.append(Body("heart", slot, x=x, y=y - 0.85, z=1))
        beasts = _whole(torch.stack([s.beast_at[world], s.beast_born[world]], 1))
        for slot in cast("list[int]", (s.beast[world] >= 0).nonzero()[:, 0].tolist()):
            at, born = beasts[slot]
            kind = "deer" if slot < nature.deer_places(self.animals) else "wolf"
            x, y = at % columns + 0.5, at // columns + 0.4
            bodies.append(Body(kind, slot + born * self.animals, x=x, y=y, z=0))
        names = {CLOUD: "cloud", LIGHTNING: "lightning", METEOR: "meteor", BLAST: "blast"}
        sky = _whole(torch.stack([s.sky[world], s.sky_at[world], s.sky_left[world]], 1))
        for slot, (what, at, left) in enumerate(sky):
            if what:
                x, y = at % columns + 0.5, at // columns + 0.5
                falls = 2.0 * left if what == METEOR else 0
                y += {CLOUD: 3.0, LIGHTNING: 0.0}.get(what, 0.0)
                high = 2 + {METEOR: 1.5 * falls, CLOUD: 4.0}.get(what, 0.0)
                bodies.append(Body(names[what], slot, x=x + falls, y=y + 1.5 * falls, z=high))
        return bodies

    def _closest(self, s: State, world: int) -> tuple[Tensor, Tensor]:
        """The best friend of everybody who is not family, and the worst enemy."""
        bond, slots = s.bond[world], self.land.slots
        kin = (s.family[world, :, None] == s.family[world]) | (s.spouse[world, :, None] == slots)
        for parent in s.parents[world].unbind(1):
            kin = kin | (parent[:, None] == slots) | (parent[:, None] == slots).mT
        best, friend = bond.masked_fill(kin, 0).max(1)
        worst, rival = bond.min(1)
        friend = torch.where(best >= ties.FRIENDS - 0.15, friend, ties.NOBODY)
        rival = torch.where(worst <= ties.RIVALS, rival, ties.NOBODY)
        return friend.expand(len(s.alive), -1), rival.expand(len(s.alive), -1)

    def _crowns(
        self,
        s: State,
        world: int,
        rows: Sequence[Sequence[int]],
        spots: Mapping[int, tuple[float, float]],
    ) -> Sequence[Body]:
        """One for each kingdom, above the head of its ruler."""
        kingdoms = [s.king, s.focus, s.rations, s.studies, s.title, s.house]
        kingdoms += [self.land.sum(s, s.alive), self.land.tally(s).sum(2), *s.stock.unbind(2)]
        whole = _whole(torch.stack([part[world] for part in kingdoms], 1))
        insight = (s.insight / politics.price(s)).clamp(max=1)
        loyal = self.land.sum(s, s.loyalty) / self.land.sum(s, s.alive).clamp(min=1)
        fierce = s.gifts[..., FIERCE].gather(1, s.king)
        parts = torch.stack([loyal, insight, fierce], 2)[world]
        shares = cast("list[list[float]]", (parts * 50).round().div(50).tolist())
        relation, knows = _whole(s.relation[world]), _whole(s.knows[world])
        bodies: list[Body] = []
        for k in cast("list[int]", (s.hall[world] > 0).nonzero()[:, 0].tolist()):
            king, focus, rations, studies, title, house, *counts = whole[k]
            if king not in spots:
                continue
            x, y = spots[king]
            foe = next((whole[j][4] + 1 for j, r in enumerate(relation[k]) if r == WAR), 0)
            ally = next((whole[j][4] + 1 for j, r in enumerate(relation[k]) if r == ALLIANCE), 0)
            values = (k + 1, title, king, house, *counts, shares[k][0], foe, ally)
            values = (*values, focus, rations, studies, *shares[k][1:], *knows[k])
            bodies.append(Body("ruler", k, x=x, y=y - 0.75, z=1, values=values))
        return bodies

    def numbers(self, s: State, world: int) -> Sequence[float]:
        laws = cast("list[float]", s.law[world].float().tolist())
        return [*cast("list[float]", self.land.sum(s, s.alive)[world].tolist()), *laws]

    def tell(self, s: State, world: int) -> Sequence[Told]:
        titles = [words.TITLES[i] for i in _whole(s.title[world][None])[0]]
        named = _whole(torch.stack([s.name[world], s.family[world]], 1))
        people = [f"{words.NAMES[name]} {words.FAMILIES[family]}" for name, family in named]
        kings, there = _whole(torch.stack([s.king[world], s.hall[world] > 0]))
        said: list[Told] = []
        for what, k, about in _marked(s.news[world]):
            other, person = titles[about] if about < len(titles) else "", people[kings[k]]
            about_whom = ("ruler", about) if other else None
            if what == words.CROWNED:
                other, about_whom = "family" if about == 0 else "", ("person", kings[k])
            elif what in (words.LEARNED, words.FOUNDED, words.PLAGUE):
                about_whom = None
            sentence = words.sentence(what, titles[k], other, words.TECHNIQUES[about % 6], person)
            said.append(Told(words.NEWS[what], sentence, ("ruler", k), about_whom))
        begun: set[tuple[int, int]] = set()
        for what, family, about in _marked(s.saga[world]):
            if what == words.FEUD:
                begun.add((family, about))
            sentence = words.saga(what, words.FAMILIES[family], words.FAMILIES[about])
            said.append(Told(words.SAGAS[what], sentence))

        # What happens to rulers is news for everybody, and so is murder, but in a feud only the
        # first one. All else is told only to those who follow somebody's life.
        rulers = {king for king, is_there in zip(kings, there, strict=True) if is_there}
        war = _whole(self.land.at_war(s)[world])
        side, parents = _whole(s.side[world][None])[0], _whole(s.parents[world])
        deeds = _marked(s.deeds[world])
        killers = {one: about for what, one, about in deeds if what == words.DIED}
        for what, one, about in deeds:
            other = people[about] if about < len(people) else ""
            second = parents[one][1] if what == words.BORN else ties.NOBODY
            murder = what == words.DIED and bool(other) and not war[side[one]][side[about]]
            royal = murder or what in (words.BORN, words.WED)
            royal = royal and bool(rulers & {one, about, second})
            pair = sorted((named[one][1], named[about][1])) if murder else [0, 0]
            usual = bool(s.feuding[world, pair[0], pair[1]]) and tuple(pair) not in begun
            if what in (words.WED, words.FRIENDS) and one > about and (what, about, one) in deeds:
                continue  # told once for both
            sentence = words.deed(what, people[one], other, people[second] if second >= 0 else "")
            if what == words.WIDOWED and killers.get(about, len(people)) < len(people):
                sentence += f", killed by {people[killers[about]]}"
            whom = ("person", about) if other else None
            name = "murder" if murder else words.DEEDS[what]
            small = not royal and (not murder or usual)
            said.append(Told(name, sentence, ("person", one), whom, small))
            if second >= 0:
                said.append(Told(name, sentence, ("person", second), None, True))
        return said


_GIFT = torch.tensor([HARDY, SWIFT, STRONG, CLEVER])  # what each folk has more of


def total(s: State) -> Tensor:
    """`[worlds, 1]`: how many people there are."""
    return s.alive.sum(1, keepdim=True).clamp(min=1)


def _whole(values: Tensor) -> list[list[int]]:
    return cast("list[list[int]]", values.long().tolist())


def _marked(values: Tensor) -> list[tuple[int, int, int]]:
    """Where `[sorts, count]` is not 0: which sort, which one, and 1 less than the number there."""
    rows = values.nonzero()
    numbers = values[rows[:, 0], rows[:, 1]] - 1
    return [(a, b, c) for a, b, c in _whole(torch.cat([rows, numbers[:, None]], 1))]


def _draw(weights: Tensor, luck: Tensor) -> Tensor:
    """Squares at random, `[worlds, count]`, the more likely the more they weigh."""
    total = weights.cumsum(1)
    return torch.searchsorted(total, luck * total[:, -1:]).clamp(max=weights.shape[1] - 1)


def _scene(shape: tuple[int, int], kingdoms: int) -> SceneDescription:
    p, (rows, columns) = pictures, shape
    things = {
        TREE: ("tree", p.TREES),
        STUMP: ("sapling", p.SAPLING),
        BUSH: ("berries", p.BUSH),
        BARE: ("bush", p.BARE),
        ROCK: ("rock", p.ROCK),
        ORE: ("ore", p.ORE),
        PLOWED: ("field", p.FIELD[:1]),
        GREEN: ("young wheat", p.FIELD[1:2]),
        RIPE: ("ripe wheat", p.FIELD[2:]),
        HOUSE: ("house", p.HOUSE),
        HALL: ("hall", p.HALL),
        SCHOOL: ("school", p.SCHOOL),
        TOWER: ("tower", p.TOWER),
        RUIN: ("ruin", p.RUIN),
    }
    tiles = [Tile("nothing"), *(Tile(things[i][0], pictures=things[i][1]) for i in range(1, 15))]
    lands = [Tile("nobody"), *(Tile(f"kingdom {i + 1}", p.KINGDOMS[i]) for i in range(kingdoms))]
    title = Value("kingdom", 0, len(words.TITLES), words.TITLES)
    name = Value("name", 0, len(words.NAMES), words.NAMES)
    other = ("nobody", *words.TITLES)
    yes = ("no", "yes")
    person = (
        Value("side", 0, kingdoms),
        Value("look", 0, 13),
        name,
        title,
        Value("folk", 0, 4, words.FOLKS),
        Value("age", 0, 80),
        Value("doing", 0, len(OPTIONS), OPTIONS),
        Value("carries", 0, 4, GOODS),
        Value("sick", 0, 1, yes),
        Value("family", 0, len(words.FAMILIES), words.FAMILIES),
        Value("married to", of="person"),
        Value("child of", of="person"),
        Value("and of", of="person"),
        Value("best friend", of="person"),
        Value("rival", of="person"),
        Value("children", 0, 10),
        *(Value(part) for part in ("health", "fed", "loyalty", "loved")),
        *(Value(part) for part in ("strong", "clever", "hardy", "swift", "fierce")),
        *(Value(part) for part in ("farming", "craft", "fighting", "knowledge")),
    )
    ruler = (
        Value("side", 0, kingdoms),
        title._replace(name="name"),
        Value("ruled by", of="person"),
        Value("house", 0, len(words.FAMILIES), words.FAMILIES),
        *(Value(part, 0, 100) for part in ("people", "land", "food", "wood", "stone")),
        Value("loyalty"),
        Value("at war with", 0, len(other), other),
        Value("allied with", 0, len(other), other),
        Value("wants", 0, 4, words.FOCUS),
        Value("rations", 0, 3, words.RATIONS),
        Value("studies", 0, 6, words.TECHNIQUES),
        Value("insight"),
        Value("fierce"),
        *(Value(technique, 0, 1, yes) for technique in words.TECHNIQUES),
    )
    sky = (("cloud", p.CLOUD), ("lightning", p.LIGHTNING), ("meteor", p.METEOR), ("blast", p.BLAST))
    laws = ("hunger", "aging", "wars", "disasters", "feuds")
    return SceneDescription(
        dimensions=3,
        seconds_per_tick=1 / SECOND,
        low=(0, 0, 0),
        high=(columns, rows, 1),
        kinds=(
            Kind(
                "person",
                values=person,
                pictures=p.PERSON,
                look="look",
                looks=13,
                side="side",
                past=Past(parents=("child of", "and of"), partner="married to"),
            ),
            Kind(
                "ruler",
                values=ruler,
                pictures=p.CROWN,
                side="side",
                past=Past(leader="ruled by", size="people"),
            ),
            Kind("heart", (), (), None, p.HEART),
            Kind("deer", (), (), None, p.DEER),
            Kind("wolf", (), (), None, p.WOLF),
            *(Kind(what, (), (), None, drawn) for what, drawn in sky),
        ),
        numbers=(
            *(Value(f"kingdom_{i + 1}", 0, 200) for i in range(kingdoms)),
            *(Value(law, 0, 1) for law in laws),
        ),
        seen_from="above",
        layers=(
            Layer("ground", columns, rows, tuple(Tile(*ground) for ground in GROUND)),
            Layer("things", columns, rows, tuple(tiles), "things"),
            Layer("land", columns, rows, tuple(lands), "areas"),
            Layer("fire", columns, rows, (Tile("none"), Tile("fire", pictures=p.FIRE)), "effects"),
        ),
        colors=p.COLORS,
    )
