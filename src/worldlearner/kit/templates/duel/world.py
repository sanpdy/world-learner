"""Two fighters, one against one. They learn by fighting each other.

This file is the whole game, and it is yours to change:

    ATTACKS every attack, as numbers: how fast it is, how far it reaches and what it does
    make    the settings that can be changed without touching the code
    Duel    what the fighters see, can do and are rewarded for, and what there is to draw
    State   everything that changes during a fight
    start   how a fight begins
    tick    the rules, 30 times a second
    see     what each fighter is told
    draw    where everything is on the screen, down to the arms and legs

`wl check` finds mistakes, `wl dev` shows the game while you edit it, and `wl train` teaches it.

Every attack has an answer. A guard stops strikes but not a throw. A jump goes over a sweep and out
of a throw. A quick jab interrupts a heavy blow before it lands. So nobody can win by doing the same
thing all the time, and a fighter has to guess what comes next: it sees the other one a little late.

The rules only use whole numbers: millimetres, ticks and points. So a fight goes the same way on
every computer, and on the GPU too.

Many fights run at once. Every tensor therefore starts with the dimension `worlds`, and then has one
row for each of the two fighters. `other(x)` swaps them. Write rules for all fights together:
`torch.where(condition, a, b)`, not `if`.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, NamedTuple

import torch
from torch import Tensor

from worldlearner.core import Between, Discrete, Field, GroupSpec, Tensors
from worldlearner.kit.ticks import Body, Dice, Happened, TickWorld
from worldlearner.scene import Color, Kind, Model, SceneDescription, Shape, Value

SECOND = 30  # ticks


class Attack(NamedTuple):
    before: int
    """Ticks until it can hit."""
    active: int
    """Ticks during which it can hit."""
    after: int
    """Ticks until the fighter can do something else."""
    reach: int
    """How far apart the middles of the fighters can be, in millimetres."""
    above: int
    """It misses whoever is higher up than this, in millimetres. From a jump, it also misses whoever
    is lower than this, so that nobody can strike without being in danger."""
    damage: int
    stun: int
    """Ticks during which whoever is hit can do nothing."""
    push: int
    """How fast whoever is hit slides back at first, in millimetres per tick."""
    tires: int
    """Stamina that it costs, and that guarding against it costs."""
    lunge: int = 0
    """How fast the attacker moves forward before it can hit, in millimetres per tick."""
    floors: bool = False
    """Whoever is hit falls down, and cannot be hit again until standing."""
    guarded: bool = True
    """A guard stops it."""


ATTACKS = {
    "jab": Attack(4, 2, 7, 1150, 700, damage=6, stun=9, push=70, tires=9),
    "heavy": Attack(13, 3, 20, 1500, 1200, damage=18, stun=16, push=150, tires=26, lunge=35),
    "sweep": Attack(8, 3, 19, 1350, 250, damage=9, stun=30, push=60, tires=20, floors=True),
    "throw": Attack(
        *(5, 2, 22, 950, 250), damage=13, stun=34, push=130, tires=20, floors=True, guarded=False
    ),
}
# What a fighter can be doing. The attacks come right after IDLE.
IDLE, JAB, HEAVY, SWEEP, THROW, GUARD, STUNNED, DOWN = range(8)

HALF = 5000  # from the middle of the arena to its edge, in millimetres
WIDE, TALL = 700, 1500  # how much room a fighter takes up
WALK, BACK, SLOWING = 105, 80, 12  # millimetres per tick
JUMP, FALL = 215, 21
CLASH = 170
HEALTH, STAMINA = 100, 100


def make(
    worlds: int,
    seconds: Annotated[int, Between(1, 600)] = 30,
    reaction: Annotated[int, Between(0, 20)] = 5,
    device: Literal["auto", "cpu", "cuda"] = "auto",
) -> "Duel":
    """Everything after `worlds` appears as a setting in the Studio.

    `reaction` is how many ticks late a fighter sees what the other one does.
    """
    return Duel(worlds, seconds, reaction, device)


@dataclass
class State:
    x: Tensor
    z: Tensor
    """Of the feet."""
    pace: Tensor
    """The speed of walking."""
    drift: Tensor
    """The speed that a jump began with."""
    slide: Tensor
    """The speed from being hit, which gets smaller."""
    rise: Tensor
    face: Tensor
    """1 if the fighter looks to the right, and -1 if to the left."""
    doing: Tensor
    left: Tensor
    """Ticks until the fighter is free again."""
    landed: Tensor
    """The present attack has hit already."""
    health: Tensor
    stamina: Tensor
    time: Tensor
    """`[worlds, 1]`: ticks until the fight is over."""
    seen: Tensor
    """`[worlds, 2, reaction + 1, numbers]`: what each looked like lately, the newest last."""


def other(value: Tensor) -> Tensor:
    """The same for the opponent of each fighter."""
    return value.flip(1)


class Duel(TickWorld[State]):
    def __init__(self, worlds: int, seconds: int, reaction: int, device: str) -> None:
        self.time, self.reaction = seconds * SECOND, reaction
        looks = 5 + 8 + 1
        fighter = GroupSpec(
            slots=2,
            observation={
                "me": Field((looks + 3,), meaning="height, speeds, energy, what I do, the walls"),
                "opponent": Field((looks,), meaning="the same, but a little late"),
                "between": Field((2,), meaning="how far the opponent is, and whether I face it"),
                "time": Field((1,), meaning="how much is left"),
            },
            action={
                "feet": Discrete(("back", "stay", "forward", "jump")),
                "hands": Discrete(("nothing", *ATTACKS, "guard")),
            },
            reward_terms=("won", "damage"),
            rivals="won",
        )
        super().__init__(
            *(worlds, {"fighter": fighter}, _scene()),
            max_ticks=self.time + 1,
            device=device,
            scripted={"novice": self.novice, "brawler": self.brawler, "expert": self.expert},
        )

        def table(row: Sequence[int]) -> Tensor:
            """Looked up with `doing`, and 0 for everything that is not an attack."""
            return torch.tensor([0, *row, 0, 0, 0], device=self.device)

        columns = zip(*ATTACKS.values(), strict=True)
        self.attack = {
            name: table([int(v) for v in column])
            for name, column in zip(Attack._fields, columns, strict=True)
        }
        self.length = self.attack["before"] + self.attack["active"] + self.attack["after"]

    def start(self, dice: Dice) -> State:
        side = torch.tensor([[-1, 1]], device=self.device).expand(self.num_worlds, -1)
        zero = torch.zeros_like(side)
        apart = 1200 + dice.whole(800, 1)
        s = State(
            x=side * apart,
            z=zero,
            pace=zero,
            drift=zero,
            slide=zero,
            rise=zero,
            face=-side,
            doing=zero,
            left=zero,
            landed=zero.bool(),
            health=zero + HEALTH,
            stamina=zero + STAMINA,
            time=zero[:, :1] + self.time,
            seen=zero[:, :, None, None].float(),
        )
        s.seen = self._looks(s)[:, :, None].expand(-1, -1, self.reaction + 1, -1)
        return s

    def free(self, s: State) -> Tensor:
        return (s.doing == IDLE) | (s.doing == GUARD)

    def legal(self, s: State) -> Mapping[str, Tensors]:
        free, ground = self.free(s), s.z == 0
        can = free & ground
        feet = torch.stack([can, torch.ones_like(can), can, can], -1)
        hands = [torch.ones_like(free)]
        for name, attack in ATTACKS.items():
            hands.append(free & (s.stamina >= attack.tires) & (ground | (name == "jab")))
        return {"fighter": {"feet": feet, "hands": torch.stack([*hands, can], -1)}}

    def tick(self, s: State, act: Mapping[str, Tensors], dice: Dice) -> Happened:
        feet, hands = act["fighter"]["feet"], act["fighter"]["hands"]
        a = self.attack

        # Begin something new. The order of the hands is the same as that of `doing`.
        free, ground = self.free(s), s.z == 0
        begins = free & (hands >= JAB) & (hands <= THROW)
        s.face = torch.where(free & ground & (s.x != other(s.x)), (other(s.x) - s.x).sign(), s.face)
        s.doing = torch.where(free, hands, s.doing)
        s.left = torch.where(free, self.length[s.doing], s.left)
        s.landed = s.landed & ~free
        s.stamina = s.stamina - begins * a["tires"][s.doing]

        # Walk, jump, lunge, slide and fall.
        walks = (s.doing == IDLE) & ground
        way = torch.where(feet == 2, WALK, torch.where(feet == 0, -BACK, 0)) * s.face
        jumps = walks & (feet == 3)
        s.drift = torch.where(ground, 0, s.drift)
        # A jump keeps the speed that the fighter had been walking with, so it can go over somebody.
        s.drift = torch.where(jumps, WALK * s.face, s.drift)
        s.rise = torch.where(jumps, JUMP, s.rise)
        done = self.length[s.doing] - s.left
        lunges = (done < a["before"][s.doing]) * a["lunge"][s.doing] * s.face
        s.pace = walks * ~jumps * way
        s.x = s.x + s.pace + s.drift + lunges + s.slide
        s.slide = s.slide.sign() * (s.slide.abs() - SLOWING).clamp(min=0)
        s.z = (s.z + s.rise).clamp(min=0)
        s.rise = torch.where(s.z > 0, s.rise - FALL, 0)
        s.x = self._apart(s.x, s.z)

        # Who is hit? Both can be, in the same tick.
        ahead = (other(s.x) - s.x) * s.face
        higher = other(s.z) - s.z
        strikes = (done >= a["before"][s.doing]) & (done < (a["before"] + a["active"])[s.doing])
        near = (ahead >= -WIDE // 2) & (ahead <= a["reach"][s.doing])
        near = near & (higher.abs() <= a["above"][s.doing])
        hits = strikes & ~s.landed & near & (other(s.doing) != DOWN) & (other(s.health) > 0)
        # The same attack at the same time cancels out, and sends both of them back.
        clash = hits & other(hits) & (s.doing == other(s.doing))
        s.landed = s.landed | hits
        hits = hits & ~clash
        guarded = hits & (other(s.doing) == GUARD) & (a["guarded"][s.doing] == 1)
        guarded = guarded & (other(s.face) == -s.face)
        clean = hits & ~guarded

        # What that does to them. From here on `with_` is what each fighter was hit with.
        with_ = other(s.doing)
        hurt = other(clean) * a["damage"][with_]
        s.health = (s.health - hurt).clamp(min=0)
        s.stamina = s.stamina - other(guarded) * a["tires"][with_] * 2
        broken = other(guarded) & (s.stamina < 0)
        pushed = torch.where(other(clean), a["push"][with_], other(guarded) * a["push"][with_] // 2)
        s.slide = torch.where(other(hits), pushed * other(s.face), s.slide)
        s.slide = torch.where(clash, -CLASH * s.face, s.slide)
        floored = other(clean) & (a["floors"][with_] == 1)
        s.left = (s.left - 1).clamp(min=0)
        s.left = torch.where(other(clean), a["stun"][with_], s.left)
        s.left = torch.where(broken, SECOND, s.left)
        s.doing = torch.where(other(clean) | broken, STUNNED, s.doing)
        s.doing = torch.where(floored, DOWN, s.doing)
        s.doing = torch.where((s.left == 0) & (s.doing != GUARD), IDLE, s.doing)
        rests = (s.doing == IDLE) | (s.doing == DOWN)
        s.stamina = (s.stamina + rests).clamp(0, STAMINA)

        # When time is up, whoever has more health wins.
        s.time = s.time - 1
        over = (s.health == 0).any(1) | (s.time[:, 0] == 0)
        ahead = (s.health - other(s.health)).sign()
        s.seen = torch.cat([s.seen[:, :, 1:], self._looks(s)[:, :, None]], 2)
        return Happened(
            reward={
                "fighter": {
                    "won": (over[:, None] * ahead).float(),
                    "damage": (other(hurt) - hurt).float() / HEALTH,
                }
            },
            over=over,
            events={
                "fighter": {
                    "hit": hurt > 0,
                    "guarded": other(guarded),
                    "clash": clash,
                    "won": over[:, None] & (ahead > 0),
                }
            },
        )

    def _apart(self, x: Tensor, z: Tensor) -> Tensor:
        """Nobody can stand inside the other one, or outside the arena."""
        x = x.clamp(-HALF, HALF)
        gap = x[:, 1] - x[:, 0]
        right = torch.where(gap >= 0, 1, -1)  # 1 if the second fighter is on the right
        meet = (gap.abs() < WIDE) & ((z[:, 0] - z[:, 1]).abs() < TALL)
        each = (WIDE - gap.abs() + 1) // 2
        first = (x[:, 0] - right * each).clamp(-HALF, HALF)
        second = (x[:, 1] + right * each).clamp(-HALF, HALF)
        # At the edge only the one who has room gives way.
        second = torch.where((second - first) * right < WIDE, first + right * WIDE, second)
        second = second.clamp(-HALF, HALF)
        first = torch.where((second - first) * right < WIDE, second - right * WIDE, first)
        return torch.where(meet[:, None], torch.stack([first, second], 1), x)

    def _looks(self, s: State) -> Tensor:
        """What everybody can see of a fighter: `[worlds, 2, numbers]`."""
        forward = (s.pace + s.drift + s.slide) * s.face
        numbers = (
            s.z / TALL,
            s.rise / JUMP,
            forward / WALK,
            s.health / HEALTH,
            s.stamina / STAMINA,
        )
        doing = torch.nn.functional.one_hot(s.doing, 8).float()
        return torch.cat([torch.stack(numbers, -1), doing, (s.left / SECOND)[..., None]], -1)

    def see(self, s: State) -> Mapping[str, Tensors]:
        # Everything is told from the fighter's own side, so that left and right do not matter.
        toward = torch.where(other(s.x) >= s.x, 1, -1)
        toward[:, 1] = -toward[:, 0]
        far = (other(s.x) - s.x).abs()
        me = (
            (HALF - s.x * toward) / HALF,
            (HALF + s.x * toward) / HALF,
            s.landed.float(),
        )
        between = far / 2000, (s.face == toward).float()
        return {
            "fighter": {
                "me": torch.cat([s.seen[:, :, -1], torch.stack(me, -1)], -1),
                "opponent": other(s.seen[:, :, 0]),
                "between": torch.stack(between, -1),
                "time": (s.time.expand(-1, 2) / self.time)[..., None],
            }
        }

    # Players with fixed rules, to measure and to learn from. They see what an agent sees.

    def _view(self, s: State) -> tuple[Tensor, Tensor, Tensor, Mapping[str, Tensor]]:
        late = other(s.seen[:, :, 0])
        return (
            (other(s.x) - s.x).abs(),
            late[..., 5:13].argmax(-1),
            late[..., 0],
            self.legal(s)["fighter"],
        )

    def _allowed(
        self, feet: Tensor, hands: Tensor, legal: Mapping[str, Tensor]
    ) -> Mapping[str, Tensors]:
        """Stand still, or do nothing, where the wish is not possible."""
        can = legal["feet"].gather(-1, feet[..., None])[..., 0]
        may = legal["hands"].gather(-1, hands[..., None])[..., 0]
        return {
            "fighter": {"feet": torch.where(can, feet, 1), "hands": torch.where(may, hands, IDLE)}
        }

    def novice(self, s: State, dice: Dice) -> Mapping[str, Tensors]:
        """Walks up and hits with whatever comes to mind, now and then."""
        far, _, _, legal = self._view(s)
        feet = torch.where(far > 1100, 2, 1)
        hands = torch.where((far < 1600) & (dice.whole(100, 2) < 15), JAB + dice.whole(4, 2), IDLE)
        return self._allowed(feet, hands, legal)

    def brawler(self, s: State, dice: Dice) -> Mapping[str, Tensors]:
        """Always attacks, with something that reaches."""
        far, _, _, legal = self._view(s)
        luck = dice.whole(100, 2)
        close = torch.where(luck < 45, JAB, torch.where(luck < 70, THROW, SWEEP))
        middle = torch.where(luck < 12, HEAVY, torch.where(luck < 24, SWEEP, IDLE))
        hands = torch.where(far < 900, close, torch.where(far < 1400, middle, IDLE))
        return self._allowed(torch.where(far > 850, 2, 1), hands, legal)

    def expert(self, s: State, dice: Dice) -> Mapping[str, Tensors]:
        """Guards out of reach of a throw, strikes back at once, and is quick when close."""
        far, doing, high, legal = self._view(s)
        luck = dice.whole(100, 2)
        attacks = (doing >= JAB) & (doing <= THROW)
        feet = torch.where(far > 1250, 2, torch.where(far < 1000, 0, 1))
        near = torch.where(luck < 60, JAB, torch.where(luck < 80, THROW, IDLE))
        apart = torch.where(luck < 5, SWEEP, torch.where(luck < 20, JAB, GUARD))
        hands = torch.where(far < 1000, near, torch.where(far < 1300, apart, IDLE))
        hands = torch.where((far >= 1000) & (far < 1700) & attacks, GUARD, hands)
        hands = torch.where((far < 940) & (doing == GUARD), THROW, hands)
        hands = torch.where((far < 1150) & (high > 0), JAB, hands)
        # Its guard was just hit, so the other one is still busy. The push tells with what.
        push = torch.where(s.doing == GUARD, s.slide.abs(), 0)
        hands = torch.where(push > 0, JAB, hands)
        hands = torch.where(push == ATTACKS["heavy"].push // 2, HEAVY, hands)
        hands = torch.where((doing == STUNNED) & (far < 1100), JAB, hands)
        return self._allowed(feet, hands, legal)

    def draw(self, s: State, world: int) -> Sequence[Body]:
        bodies = [Body("floor", 0, 0, 0)]
        for i in range(2):
            name = ("red", "blue")[i]
            pose = _pose(
                doing=int(s.doing[world, i]),
                done=int(self.length[s.doing[world, i]] - s.left[world, i]),
                left=int(s.left[world, i]),
                stride=float(s.x[world, i] * s.face[world, i]) / 1000,
                walking=bool(s.pace[world, i] != 0),
                air=float(s.z[world, i]) / 1000,
                beaten=int(s.health[world, i]) == 0,
            )
            x, z, face = (
                float(s.x[world, i]) / 1000,
                float(s.z[world, i]) / 1000,
                int(s.face[world, i]),
            )
            energy = float(s.health[world, i]), float(s.stamina[world, i])
            for kind, number, px, pz, y, turn in pose:
                kind = kind.replace("team", name)
                values = energy if kind == "fighter" else ()
                # First it looks to its side, and then it leans.
                w, v = math.cos(face * turn / 2), math.sin(face * turn / 2)
                bodies.append(
                    Body(
                        kind,
                        i if kind == "fighter" else 2 * number + i,
                        x + face * px,
                        z + pz,
                        face * y,
                        values=values,
                        rotation=(w, 0, v, 0) if face > 0 else (0, v, 0, w),
                    )
                )
        return bodies

    def numbers(self, s: State, world: int) -> Sequence[float]:
        return (float(s.time[world, 0]) / SECOND,)


# From here on only what the fighters look like, in metres. Nothing of it changes the fight.

THIGH, SHIN, UPPER, LOWER, SPINE = 0.43, 0.43, 0.29, 0.29, 0.5


class Pose(NamedTuple):
    """Seen from the side, looking right, with the middle of the fighter at 0."""

    hip: tuple[float, float]
    lean: tuple[float]
    front_foot: tuple[float, float]
    back_foot: tuple[float, float]
    front_hand: tuple[float, float]
    back_hand: tuple[float, float]


READY = Pose((0, 0.78), (0.12,), (0.26, 0), (-0.27, 0), (0.44, 1.26), (0.27, 1.16))
POSES = {
    GUARD: Pose((-0.04, 0.74), (0.0,), (0.24, 0), (-0.28, 0), (0.31, 1.38), (0.28, 1.12)),
    STUNNED: Pose((-0.1, 0.76), (-0.42,), (0.24, 0), (-0.3, 0), (0.12, 0.98), (-0.25, 0.92)),
    DOWN: Pose((-0.1, 0.16), (-1.5,), (0.72, 0.06), (0.62, 0.12), (-0.55, 0.06), (-0.35, 0.1)),
}
# For each attack, how the fighter swings back, and how it strikes.
STRIKES = {
    JAB: (
        Pose((-0.03, 0.78), (0.05,), (0.26, 0), (-0.27, 0), (0.25, 1.2), (0.25, 1.2)),
        Pose((0.12, 0.76), (0.2,), (0.34, 0), (-0.27, 0), (0.9, 1.3), (0.24, 1.18)),
    ),
    HEAVY: (
        Pose((-0.1, 0.74), (-0.22,), (0.22, 0.1), (-0.3, 0), (0.38, 1.25), (-0.5, 1.2)),
        Pose((0.3, 0.7), (0.5,), (0.6, 0), (-0.3, 0), (0.25, 1.0), (1.25, 1.12)),
    ),
    SWEEP: (
        Pose((-0.05, 0.55), (0.3,), (0.15, 0.1), (-0.25, 0), (0.4, 0.95), (0.1, 0.8)),
        Pose((0.12, 0.44), (-0.3,), (0.98, 0.08), (-0.2, 0), (0.25, 0.9), (-0.45, 0.5)),
    ),
    THROW: (
        Pose((0, 0.72), (0.15,), (0.26, 0), (-0.27, 0), (0.2, 1.05), (0.15, 0.95)),
        Pose((0.2, 0.7), (0.38,), (0.42, 0), (-0.27, 0), (0.85, 1.2), (0.82, 1.0)),
    ),
}


def _between(a: Pose, b: Pose, part: float) -> Pose:
    part = min(1.0, max(0.0, part))
    part = part * part * (3 - 2 * part)  # begin and end slowly
    mixed = (
        tuple(x + (y - x) * part for x, y in zip(p, q, strict=True))
        for p, q in zip(a, b, strict=True)
    )
    return Pose(*mixed)  # pyright: ignore[reportArgumentType]


def _pose(
    doing: int, done: int, left: int, stride: float, walking: bool, air: float, beaten: bool
) -> list[tuple[str, int, float, float, float, float]]:
    """Kind, number, x, z, y and turn of every part of the body."""
    pose = POSES.get(doing, READY)
    if doing in STRIKES:
        back, strike = STRIKES[doing]
        attack = tuple(ATTACKS.values())[doing - JAB]
        half = attack.before / 2
        if done < half:
            pose = _between(READY, back, done / half)
        elif done < attack.before:
            pose = _between(back, strike, (done - half) / half)
        else:
            pose = _between(strike, READY, (done - attack.before - attack.active) / attack.after)
    elif beaten:
        pose = POSES[DOWN]
    elif doing in (STUNNED, DOWN):
        pose = _between(READY, pose, left / 9)  # gets up again at the end
    if walking:
        phase = stride * math.tau / 1.1
        front, rear = 0.24 * math.sin(phase), -0.24 * math.sin(phase)
        pose = pose._replace(
            front_foot=(0.12 + front, 0.13 * max(0.0, math.cos(phase))),
            back_foot=(-0.12 + rear, 0.13 * max(0.0, -math.cos(phase))),
        )
    if air > 0 and doing != DOWN:
        tuck = min(1.0, air / 0.5)
        pose = pose._replace(front_foot=(0.24, 0.3 * tuck), back_foot=(-0.2, 0.18 * tuck))

    (hx, hz), (lean,) = pose.hip, pose.lean
    sx, sz = hx + SPINE * math.sin(lean), hz + SPINE * math.cos(lean)
    parts = [("fighter", 0, (hx + sx) / 2, (hz + sz) / 2, 0.0, lean)]
    parts.append(("team_vest", 0, (hx + sx) / 2, (hz + sz) / 2, 0.0, lean))
    limbs = (
        ("thigh", "shin", "team_boot", hx, hz, THIGH, SHIN, 1, pose.front_foot, 0.1, -0.1),
        ("thigh", "shin", "team_boot", hx, hz, THIGH, SHIN, 1, pose.back_foot, 0.1, 0.1),
        ("upper", "lower", "team_glove", sx, sz, UPPER, LOWER, -1, pose.front_hand, 0.0, -0.21),
        ("upper", "lower", "team_glove", sx, sz, UPPER, LOWER, -1, pose.back_hand, 0.0, 0.21),
    )
    for i, (one, two, end, x, z, long, short, bend, to, lift, y) in enumerate(limbs):
        (kx, kz), (ex, ez) = _reach(x, z, to[0], to[1] + lift, long, short, bend)
        parts.append((one, i % 2, (x + kx) / 2, (z + kz) / 2, y, math.atan2(x - kx, z - kz)))
        parts.append((two, i % 2, (kx + ex) / 2, (kz + ez) / 2, y, math.atan2(kx - ex, kz - ez)))
        parts.append((end, i % 2, ex, ez, y, 0.0 if doing != DOWN and not beaten else lean))
    return parts


def _reach(
    x: float, z: float, to_x: float, to_z: float, long: float, short: float, bend: int
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Where the knee or elbow is, and the end, when a limb reaches for something."""
    far = max(1e-6, math.hypot(to_x - x, to_z - z))
    way_x, way_z = (to_x - x) / far, (to_z - z) / far
    far = min(far, (long + short) * 0.999)
    along = (long**2 - short**2 + far**2) / (2 * far)
    aside = math.sqrt(max(0.0, long**2 - along**2)) * bend
    joint = x + way_x * along - way_z * aside, z + way_z * along + way_x * aside
    return joint, (x + way_x * far, z + way_z * far)


# Where the pieces of the model hang, if there is one.
PIECES = {
    "chest": (0.0, 1.13),
    "vest": (0.0, 1.13),
    "thigh": (0.0, 0.7),
    "shin": (0.0, 0.3),
    "boot": (0.0, 0.1),
    "upper": (-0.21, 1.2),
    "lower": (-0.21, 0.95),
    "glove": (-0.21, 0.78),
}


def _piece(name: str) -> Model:
    y, z = PIECES[name]
    return Model("fighter", name, scale=1, at=(0, -y, -z))


def _scene() -> SceneDescription:
    def limb(name: str, length: float, thick: float) -> Kind:
        shape = Shape("capsule", (thick, length + thick))
        return Kind(name, (shape,), color="white", model=_piece(name))

    chest = Shape("capsule", (0.27, 0.62)), Shape("sphere", (0.25,), (0.0, 0.0, 0.5))
    energy = Value("health", 0, HEALTH), Value("stamina", 0, STAMINA)
    kinds = [
        Kind("floor", _arena(), color="gray", model=Model("arena", scale=1)),
        Kind("fighter", chest, energy, color="white", model=_piece("chest")),
    ]
    team: Color
    for team in ("red", "blue"):
        vest = Shape("box", (0.31, 0.36, 0.42), (0.0, 0.0, 0.04))
        band = Shape("cylinder", (0.27, 0.06), (0.0, 0.0, 0.54))
        kinds += [
            Kind(f"{team}_vest", (vest, band), color=team, model=_piece("vest")),
            Kind(
                f"{team}_glove",
                (Shape("sphere", (0.16,)),),
                color=team,
                model=_piece("glove"),
            ),
            Kind(
                f"{team}_boot",
                (Shape("box", (0.27, 0.13, 0.11), (0.05, 0.0, -0.045)),),
                color=team,
                model=_piece("boot"),
            ),
        ]
    kinds += [limb("thigh", THIGH, 0.16), limb("shin", SHIN, 0.13)]
    kinds += [limb("upper", UPPER, 0.12), limb("lower", LOWER, 0.1)]
    return SceneDescription(
        dimensions=2,
        seconds_per_tick=1 / SECOND,
        low=(-3.4, -0.8, 0.0),
        high=(3.4, 0.8, 2.1),
        kinds=tuple(kinds),
        numbers=(Value("seconds_left", 0, 30),),
        follow="fighter",
        ground="grass",
    )


def _arena() -> tuple[Shape, ...]:
    wide = 2 * HALF / 1000 + 1.0
    posts = [
        Shape("cylinder", (0.12, 1.5), (side * wide / 2, y, 0.75))
        for side in (-1, 1)
        for y in (-1.3, 1.3)
    ]
    ropes = [Shape("box", (wide, 0.04, 0.04), (0.0, 1.3, z)) for z in (0.5, 0.95, 1.4)]
    return Shape("box", (wide, 2.8, 0.08), (0.0, 0.0, -0.04)), *posts, *ropes
