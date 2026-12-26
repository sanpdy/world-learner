"""A runner collects gems on ledges while rocks fall from the sky.

This file is the whole game, and it is yours to change:

    make    the settings that can be changed without touching the code
    Runner  what the agent sees, can do and is rewarded for, and what there is to draw
    State   everything that changes during an episode
    start   how an episode begins
    tick    the rules, 30 times a second
    see     what the agent is told
    draw    where everything is on the screen

`wl check` finds mistakes, `wl dev` shows the game while you edit it, and `wl train` teaches it.

Hundreds of games run at once. Every tensor therefore starts with the dimension `worlds`. Here the
second one is `agents` for the runner, 1 for the gem and `rocks` for the rocks, so that they can be
combined directly. Write rules for all games together: `torch.where(condition, a, b)`, not `if`.
Random numbers come from `dice`, never from `torch.rand`, so that episodes can be repeated.

If training does not help, `wl evaluate` shows what each reward paid, next to acting at random. A
reward that random actions almost never earn needs another one that leads the way to it, such as
"closer" here. A harder game also needs more `steps` in training.json.

For a game seen from above, give the scene `seen_from="above"` and move things along x and y. Then
z is the height above the floor.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal

import torch
from torch import Tensor

from worldlearner.core import Between, Discrete, Field, GroupSpec, Tensors
from worldlearner.kit.ticks import Body, Dice, Happened, TickWorld
from worldlearner.scene import Kind, Model, SceneDescription, Shape, Value

# Metres, seconds and metres per second. x points right and z up.
SECOND = 30  # ticks
EDGE, SKY = 6.0, 8.0
SPEED, JUMP = 5.0, 10.5
TALL, REACH = 1.0, 0.65
HEARTS = 3
# The middle, the top and half the width of each place to stand. The first one is the ground.
LEDGES = ((0.0, 0.0, EDGE + 1), (-3.4, 1.7, 1.4), (3.4, 1.7, 1.4), (0.0, 3.4, 1.4))


def make(
    worlds: int,
    gravity: Annotated[float, Between(1, 100)] = 25.0,
    rocks: Annotated[int, Between(1, 20)] = 3,
    device: Literal["auto", "cpu", "cuda"] = "cpu",
) -> "Runner":
    """Everything after `worlds` appears as a setting in the Studio."""
    return Runner(worlds, gravity, rocks, device)


@dataclass
class State:
    x: Tensor
    z: Tensor
    """Of the feet."""
    speed_x: Tensor
    speed_z: Tensor
    standing: Tensor
    hearts: Tensor
    safe: Tensor
    """Ticks during which nothing can hurt the runner, after a hit."""
    score: Tensor
    gem_x: Tensor
    gem_z: Tensor
    gem_number: Tensor
    rock_x: Tensor
    rock_z: Tensor
    rock_speed: Tensor
    rock_number: Tensor


class Runner(TickWorld[State]):
    def __init__(self, worlds: int, gravity: float, rocks: int, device: str) -> None:
        self.gravity, self.rocks = gravity, rocks
        runner = GroupSpec(
            slots=1,
            observation={
                "me": Field((6,), meaning="place, speed, standing, hearts"),
                "gem": Field((2,), meaning="where it is from me"),
                "rocks": Field((rocks, 3), meaning="where each is from me, and its speed"),
            },
            action={
                "move": Discrete(("left", "stay", "right")),
                "jump": Discrete(("no", "yes")),
            },
            reward_terms=("gem", "hit", "closer"),
        )
        ledge = tuple(Shape("box", (2 * w, 1.2, 0.2), (x, 0.0, z - 0.1)) for x, z, w in LEDGES[1:])
        scene = SceneDescription(
            dimensions=2,
            seconds_per_tick=1 / SECOND,
            low=(-EDGE, -1.0, 0.0),
            high=(EDGE, 1.0, 6.0),
            kinds=(
                Kind("ledge", ledge, color="gray"),
                Kind(
                    "ground",
                    (Shape("box", (2 * EDGE + 1, 1.6, 0.1), (0.0, 0.0, -0.05)),),
                    color="white",
                ),
                Kind(
                    "rock",
                    (Shape("box", (0.5, 0.5, 0.5)), Shape("sphere", (0.64,))),
                    color="red",
                    model=Model("meteor"),
                ),
                Kind(
                    "runner",
                    (Shape("capsule", (0.5, TALL), (0.0, 0.0, TALL / 2)),),
                    (Value("hearts", 0, HEARTS),),
                    color="blue",
                    model=Model("person"),
                ),
                Kind(
                    "gem",
                    (Shape("box", (0.34, 0.34, 0.34)),),
                    color="gold",
                    model=Model("gem", scale=1, at=(0, 0, -0.19)),
                ),
            ),
            numbers=(Value("score", 0, 20),),
        )
        super().__init__(worlds, {"runner": runner}, scene, max_ticks=20 * SECOND, device=device)
        self.ledge_x, self.ledge_z, self.ledge_half = torch.tensor(LEDGES, device=device).T

    def start(self, dice: Dice) -> State:
        zero = torch.zeros(self.num_worlds, 1, device=self.device)
        gem_x, gem_z = self._gem(dice)
        return State(
            x=dice.uniform(-2, 2, 1),
            z=zero,
            speed_x=zero,
            speed_z=zero,
            standing=zero.bool(),
            hearts=zero + HEARTS,
            safe=zero,
            score=zero,
            gem_x=gem_x,
            gem_z=gem_z,
            gem_number=zero.long(),
            rock_x=dice.uniform(-EDGE, EDGE, self.rocks),
            rock_z=dice.uniform(SKY, 2 * SKY, self.rocks),
            rock_speed=dice.uniform(3, 5, self.rocks),
            rock_number=torch.zeros_like(zero.long()).expand(-1, self.rocks),
        )

    def _gem(self, dice: Dice) -> tuple[Tensor, Tensor]:
        """A random place just above a random ledge."""
        at = dice.whole(len(LEDGES), 1)
        side = dice.uniform(-0.8, 0.8, 1)
        return self.ledge_x[at] + side * self.ledge_half[at], self.ledge_z[at] + TALL / 2

    def _landing(self, x: Tensor, before: Tensor, after: Tensor) -> Tensor:
        """The height of the ledge that something falls onto in this tick, or minus infinity."""
        above = (x[..., None] - self.ledge_x).abs() <= self.ledge_half
        through = (before[..., None] >= self.ledge_z) & (after[..., None] <= self.ledge_z)
        return self.ledge_z.where(above & through, -torch.inf).amax(-1)

    def _distance(self, s: State, x: Tensor, z: Tensor) -> Tensor:
        """From the middle of the runner."""
        return torch.hypot(x - s.x, z - (s.z + TALL / 2))

    def tick(self, s: State, act: Mapping[str, Tensors], dice: Dice) -> Happened:
        far = self._distance(s, s.gem_x, s.gem_z)

        # Move and land.
        wanted = (act["runner"]["move"] - 1) * SPEED
        s.speed_x = s.speed_x + 0.3 * (wanted - s.speed_x)
        jumps = (act["runner"]["jump"] == 1) & s.standing
        s.speed_z = torch.where(jumps, JUMP, s.speed_z - self.gravity / SECOND)
        before = s.z
        s.x = (s.x + s.speed_x / SECOND).clamp(-EDGE, EDGE)
        s.z = s.z + s.speed_z / SECOND
        landing = self._landing(s.x, before, s.z)
        s.standing = landing > -torch.inf
        s.z = torch.where(s.standing, landing, s.z)
        s.speed_z = s.speed_z.masked_fill(s.standing, 0)

        # Collect the gem, and another one appears.
        near = self._distance(s, s.gem_x, s.gem_z)
        got = near < REACH
        gem_x, gem_z = self._gem(dice)
        s.gem_x, s.gem_z = torch.where(got, gem_x, s.gem_x), torch.where(got, gem_z, s.gem_z)
        s.gem_number = s.gem_number + got
        s.score = s.score + got

        # Rocks fall until they hit a ledge or the runner, and then start again at the top.
        above = s.rock_z
        s.rock_z = above - s.rock_speed / SECOND
        touches = self._distance(s, s.rock_x, s.rock_z) < REACH
        hit = touches.any(1, keepdim=True) & (s.safe <= 0)
        s.hearts = s.hearts - hit.float()
        s.safe = torch.where(hit, SECOND, s.safe - 1).clamp(min=0)
        gone = touches | (self._landing(s.rock_x, above, s.rock_z) > -torch.inf)
        s.rock_x = torch.where(gone, dice.uniform(-EDGE, EDGE, self.rocks), s.rock_x)
        s.rock_z = torch.where(gone, dice.uniform(SKY, 1.5 * SKY, self.rocks), s.rock_z)
        s.rock_number = s.rock_number + gone

        return Happened(
            # "closer" leads the way while the agent does not know yet that gems are good.
            reward={
                "runner": {"gem": got.float(), "hit": -hit.float(), "closer": 0.1 * (far - near)}
            },
            over=(s.hearts <= 0).any(1),
            events={"runner": {"gem": got, "hit": hit}},
        )

    def see(self, s: State) -> Mapping[str, Tensors]:
        # Around -1 to 1, because networks learn best from numbers of that size.
        middle = s.z + TALL / 2
        me = (
            s.x / EDGE,
            s.z / EDGE,
            s.speed_x / SPEED,
            s.speed_z / JUMP,
            s.standing.float(),
            s.hearts / HEARTS,
        )
        gem = ((s.gem_x - s.x) / EDGE, (s.gem_z - middle) / EDGE)
        rocks = ((s.rock_x - s.x) / EDGE, (s.rock_z - middle) / EDGE, s.rock_speed / SPEED)
        return {
            "runner": {
                "me": torch.stack(me, -1),
                "gem": torch.stack(gem, -1),
                "rocks": torch.stack(rocks, -1)[:, None],
            }
        }

    def draw(self, s: State, world: int) -> Sequence[Body]:
        w = world
        lean = 0.15 * float(s.speed_x[w, 0]) / SPEED
        hearts = (float(s.hearts[w, 0]),)
        gem = int(s.gem_number[w, 0])
        bodies = [
            Body("ground", 0, 0, 0),
            Body("ledge", 0, 0, 0),
            Body("runner", 0, float(s.x[w, 0]), float(s.z[w, 0]), turn=lean, values=hearts),
            Body("gem", gem, float(s.gem_x[w, 0]), float(s.gem_z[w, 0]), turn=math.pi / 4),
        ]
        for i in range(self.rocks):
            x, z = float(s.rock_x[w, i]), float(s.rock_z[w, i])
            number = int(s.rock_number[w, i]) * self.rocks + i
            bodies.append(Body("rock", number, x, z, turn=1.5 * z))
        return bodies

    def numbers(self, s: State, world: int) -> Sequence[float]:
        return (float(s.score[world, 0]),)
