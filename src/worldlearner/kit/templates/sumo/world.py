"""Two robots try to push each other out of a ring, with real physics.

This file is the whole game, and it is yours to change:

    make    the settings that can be changed without touching the code
    bodies  the ring and the robots, in the XML format of MuJoCo, the physics engine
    Sumo    what the robots sense, can do and are rewarded for, and what there is to draw
    State   everything that changes during a match
    start   how a match begins
    tick    the rules, 50 times a second
    see     what each robot senses
    draw    where everything is

`wl check` finds mistakes, `wl dev` shows the game while you edit it, and `wl train` teaches it.

Nobody shows the robots how to stand, walk or push. Whoever falls over or leaves the ring loses. So
they first learn to stay on their feet, and then to throw the other one off. They learn by playing
against each other and against earlier versions of themselves.

Many matches run at once. Every tensor therefore starts with the dimension `worlds`, and then has a
row for each of the two robots. `other(x)` swaps them. Write rules for all matches together:
`torch.where(condition, a, b)`, not `if`.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal

import torch
from torch import Tensor

from worldlearner.core import Between, Continuous, Field, GroupSpec, Tensors
from worldlearner.kit.physics import Limb, Physics, as_seen_by, heading_of, up_of
from worldlearner.kit.ticks import Body, Dice, Happened, TickWorld
from worldlearner.scene import Color, SceneDescription, Value

SECOND = 50  # ticks
HIGH = 0.33  # the middle of a robot that stands
LEGS = 4
TEAMS = "red", "blue"


def make(
    worlds: int,
    ring: Annotated[float, Between(0.5, 10)] = 1.2,
    strength: Annotated[float, Between(0.1, 5)] = 1.0,
    seconds: Annotated[int, Between(1, 600)] = 15,
    device: Literal["auto", "cpu", "cuda"] = "auto",
) -> "Sumo":
    """Everything after `worlds` appears as a setting in the Studio.

    `ring` is its radius in metres, and `strength` says how strong the motors are.
    """
    return Sumo(worlds, ring, strength, seconds, device)


def bodies(ring: float, strength: float) -> str:
    """The ring and both robots. Geoms with a name are drawn, and shin_1 and shin_2 look the same.

    A motor pulls its joint to the angle it is told, in radians. What `contype` and `conaffinity`
    say is that a robot can touch the ground, the ring and the other robot, but not itself.
    """
    robots = "".join(_robot(i, team) for i, team in enumerate(TEAMS))
    motors = "".join(
        f'<position joint="{name}_{leg}_{i}" ctrlrange="-{far} {far}"/>'
        for i in range(2)
        for leg in range(LEGS)
        for name, far in REACH.items()
    )
    return f"""
    <mujoco>
      <compiler angle="radian"/>
      <option timestep="0.005" iterations="5" ls_iterations="8"/>
      <default>
        <joint damping="1.2" armature="0.01" limited="true"/>
        <position kp="{34 * strength}" forcerange="-{18 * strength} {18 * strength}"/>
      </default>
      <worldbody>
        <geom type="plane" size="0 0 1" pos="0 0 -0.4" contype="0" conaffinity="3"/>
        <geom name="ring" type="cylinder" size="{ring} 0.2" pos="0 0 -0.2" contype="0"
              conaffinity="3" friction="1"/>
        <geom name="rim" type="cylinder" size="{ring + 0.05} 0.18" pos="0 0 -0.22" contype="0"
              conaffinity="0"/>
        {robots}
      </worldbody>
      <actuator>{motors}</actuator>
    </mujoco>"""


REACH = {"side": 0.45, "hip": 0.75, "knee": 0.8}
"""How far each joint of a leg can turn."""


def _robot(i: int, team: str) -> str:
    touch = f'contype="{i + 1}" conaffinity="{2 - i}"'
    limbs = ""
    for leg in range(LEGS):
        x, side = 0.2 if leg < 2 else -0.2, 1 if leg % 2 else -1

        def joint(name: str, axis: str, leg: int = leg) -> str:
            far = REACH[name]
            return f'<joint name="{name}_{leg}_{i}" axis="{axis}" range="-{far} {far}"/>'

        limbs += f"""
        <body pos="{x} {side * 0.15} 0">
          {joint("side", "1 0 0")}
          {joint("hip", "0 1 0")}
          <geom name="thigh_{leg + LEGS * i}" type="capsule" size="0.04" density="600" {touch}
                fromto="0 0 0 -0.09 {side * 0.03} -0.15"/>
          <body pos="-0.09 {side * 0.03} -0.15">
            {joint("knee", "0 1 0")}
            <geom name="shin_{leg + LEGS * i}" type="capsule" size="0.028" density="600" {touch}
                  fromto="0 0 0 0.09 0 -0.14"/>
            <geom name="{team}_foot_{leg}" type="sphere" size="0.042" pos="0.09 0 -0.14"
                  density="600" friction="1.3" {touch}/>
          </body>
        </body>"""
    return f"""
      <body pos="0 0 {HIGH}">
        <freejoint/>
        <geom name="wrestler_{i}" type="box" size="0.25 0.11 0.06" density="500" {touch}/>
        <geom name="{team}_back" type="box" size="0.14 0.09 0.02" pos="-0.04 0 0.08"
              density="100" contype="0" conaffinity="0"/>
        <geom name="{team}_plow" type="box" size="0.025 0.15 0.05" pos="0.29 0 -0.02"
              euler="0 0.35 0" density="500" {touch}/>
        {limbs}
      </body>"""


def _limbs() -> dict[str, Limb]:
    """What a 3D model draws, if there is one."""
    limbs: dict[str, Limb] = {}
    for i, team in enumerate(TEAMS):
        color: Color = "red" if team == "red" else "blue"
        limbs[f"wrestler_{i}"] = Limb("wrestler", "torso", color)
        for leg in range(LEGS):
            for piece in ("thigh", "shin"):
                limbs[f"{piece}_{leg + LEGS * i}"] = Limb("wrestler", f"{piece}_{leg}", color)
    return limbs


@dataclass
class State:
    place: Tensor
    """`[worlds, 2, 7 + joints]`: the place of each robot, its rotation, and its joints."""
    speed: Tensor
    """`[worlds, 2, 6 + joints]`: how fast each of them changes."""
    action: Tensor
    """What the motors were told last."""
    time: Tensor
    """`[worlds]`: ticks until the match is over."""


def other(value: Tensor) -> Tensor:
    """The same for the opponent of each robot."""
    return value.flip(1)


class Sumo(TickWorld[State]):
    def __init__(
        self, worlds: int, ring: float, strength: float, seconds: int, device: str
    ) -> None:
        self.physics = Physics(bodies(ring, strength), worlds, device, SECOND, _limbs())
        self.ring, self.time, self.joints = ring, seconds * SECOND, LEGS * len(REACH)
        wrestler = GroupSpec(
            slots=2,
            observation={
                "balance": Field((10,), meaning="height, which way is up, speed, spin"),
                "joints": Field((2, self.joints), meaning="the angle of each, and its speed"),
                "action": Field((self.joints,), meaning="what the motors were told last"),
                "ring": Field((4,), meaning="where its middle is, how far each of us is from it"),
                "opponent": Field((10,), meaning="where it is, how it moves and stands"),
                "time": Field((1,), meaning="how much is left"),
            },
            action={"motors": Continuous(self.joints)},
            reward_terms=("won", "slow", "ground", "closer", "effort"),
            rivals="won",
        )
        team = {f"{t}_{part}": t for t in TEAMS for part in ("back", "plow", "foot")}
        kinds = self.physics.kinds(
            {
                **{"ring": "gray", "rim": "gold", "wrestler": "white"},
                **{"thigh": "gray", "shin": "white"},
                **{name: "red" if t == "red" else "blue" for name, t in team.items()},
            }
        )
        wide = ring + 0.2
        scene = SceneDescription(
            dimensions=3,
            seconds_per_tick=1 / SECOND,
            low=(-wide, -wide, -0.4),
            high=(wide, wide, 0.5),
            kinds=kinds,
            numbers=(Value("seconds_left", 0, seconds),),
        )
        # The GPU adds up in no fixed order, so there the last digits differ from time to time.
        exact = self.physics.device.type == "cpu"
        super().__init__(
            *(worlds, {"wrestler": wrestler}, scene),
            max_ticks=self.time + 1,
            device=str(self.physics.device),
            repeatable=exact,
        )
        self.reach = torch.tensor(list(REACH.values()) * LEGS, device=self.device)

    def start(self, dice: Dice) -> State:
        # Opposite each other, on a line in any direction, and looking roughly at each other.
        line = dice.uniform(-math.pi, math.pi, 1)
        line = torch.cat([line, line + math.pi], 1)
        far = dice.uniform(0.55, 0.7, 1)
        turn = line + math.pi + dice.uniform(-0.4, 0.4, 2)
        nothing = torch.zeros_like(line)
        place = (
            *(far * line.cos(), far * line.sin(), nothing + HIGH),
            *((turn / 2).cos(), nothing, nothing, (turn / 2).sin()),
        )
        bent = dice.uniform(-0.1, 0.1, 2, self.joints)
        return State(
            place=torch.cat([torch.stack(place, -1), bent], -1),
            speed=torch.zeros(self.num_worlds, 2, 6 + self.joints, device=self.device),
            action=torch.zeros(self.num_worlds, 2, self.joints, device=self.device),
            time=torch.full((self.num_worlds,), self.time, device=self.device),
        )

    def _from_middle(self, s: State) -> Tensor:
        return torch.hypot(s.place[..., 0], s.place[..., 1])

    def _apart(self, s: State) -> Tensor:
        way = s.place - other(s.place)
        return torch.hypot(way[..., 0], way[..., 1])

    def tick(self, s: State, act: Mapping[str, Tensors], dice: Dice) -> Happened:
        middle, apart = self._from_middle(s), self._apart(s)
        action = act["wrestler"]["motors"]
        moved = self.physics.step(
            s.place.flatten(1), s.speed.flatten(1), (action * self.reach).flatten(1)
        )
        s.place, s.speed = moved.place.view_as(s.place), moved.speed.view_as(s.speed)
        s.time = s.time - 1

        # Out of the ring, or fallen over.
        out = (self._from_middle(s) > self.ring) | (s.place[..., 2] < 0)
        fell = (up_of(s.place[..., 3:7])[..., 2] < 0.3) | (s.place[..., 2] < 0.4 * HIGH)
        lost = out | fell
        late = (s.time == 0) & ~lost.any(1)
        won = other(lost).float() - lost.float()

        # Whoever holds the middle and drives the other one back is winning.
        gained = middle - self._from_middle(s)
        jerk = (action - s.action).square().mean(-1)
        s.action = action
        return Happened(
            reward={
                "wrestler": {
                    "won": 2 * won,
                    # Nobody wins when time is up, and that is bad for both. Without this they learn
                    # to be careful and stand still.
                    "slow": -late[:, None].float().expand(-1, 2),
                    "ground": (gained - other(gained)) / self.ring,
                    # Leads the way at first. Both get it, so it cannot decide a match.
                    "closer": 0.2 * (apart - self._apart(s)),
                    "effort": -0.002 * jerk - 0.0005 * action.square().mean(-1),
                }
            },
            over=lost.any(1) | late,
            events={"wrestler": {"fell": fell & ~out, "out": out, "won": won > 0}},
            failed=moved.failed,
        )

    def see(self, s: State) -> Mapping[str, Tensors]:
        # Everything from each robot's own point of view, so that both can learn from it.
        turned, heading = s.place[..., 3:7], heading_of(s.place[..., 3:7])

        def ahead(way: Tensor) -> Tensor:
            """A direction on the ground, as somebody with this heading sees it."""
            x, y = way[..., :1], way[..., 1:2]
            cos, sin = heading.cos(), heading.sin()
            return torch.cat([x * cos + y * sin, y * cos - x * sin], -1)

        balance = (
            s.place[..., 2:3] / HIGH,
            up_of(turned),
            as_seen_by(turned, s.speed[..., :3]),
            s.speed[..., 3:6] / 5,
        )
        joints = torch.stack([s.place[..., 7:] / self.reach, s.speed[..., 6:] / 10], -2)
        middle = self._from_middle(s)
        ring = ahead(-s.place) / self.ring, torch.stack([middle, other(middle)], -1) / self.ring
        turn = other(heading) - heading
        opponent = (
            ahead(other(s.place) - s.place),
            (other(s.place) - s.place)[..., 2:3] / HIGH,
            ahead(other(s.speed) - s.speed),
            *(turn.cos(), turn.sin()),
            up_of(other(turned)),
        )
        return {
            "wrestler": {
                "balance": torch.cat(balance, -1).clamp(-5, 5),
                "joints": joints.clamp(-5, 5),
                "action": s.action,
                "ring": torch.cat(ring, -1),
                "opponent": torch.cat(opponent, -1).clamp(-5, 5),
                "time": (s.time / self.time)[:, None, None].expand(-1, 2, -1),
            }
        }

    def draw(self, s: State, world: int) -> Sequence[Body]:
        return self.physics.bodies(s.place[world].flatten())

    def numbers(self, s: State, world: int) -> Sequence[float]:
        return (float(s.time[world]) / SECOND,)
