"""A robot learns to walk to flags, on two legs or more.

This file is the whole game, and it is yours to change:

    make    the settings that can be changed without touching the code
    body    the robot, in the XML format of MuJoCo, the physics engine that moves it
    Walker  what the robot senses, can do and is rewarded for, and what there is to draw
    State   everything that changes during an episode
    start   how an episode begins
    tick    the rules, 50 times a second
    see     what the robot senses
    draw    where everything is

`wl check` finds mistakes, `wl dev` shows the game while you edit it, and `wl train` teaches it.

Nobody tells the robot how to walk. It gets points for coming closer to the flag, and finds out by
trying which movements of its motors do that. The physics runs on the GPU if there is one.

Many robots learn at once. Every tensor therefore starts with the dimension `worlds`. Write rules
for all of them together: `torch.where(condition, a, b)`, not `if`. Random numbers come from
`dice`, never from `torch.rand`.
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
from worldlearner.scene import Color, Kind, SceneDescription, Shape, Value

SECOND = 50  # ticks
FLAG = 0.6  # how near counts as reached
FIELD = 6.0  # the flags are at most this far from the middle, in both directions


def make(
    worlds: int,
    legs: Literal[2, 4, 6, 8] = 2,
    strength: Annotated[float, Between(0.1, 5)] = 1.0,
    device: Literal["auto", "cpu", "cuda"] = "auto",
) -> "Walker":
    """Everything after `worlds` appears as a setting in the Studio.

    `legs` can be 2, 4, 6 or 8, and `strength` says how strong the motors are.
    """
    return Walker(worlds, legs, strength, device)


def body(legs: int, strength: float) -> str:
    """The robot. Geoms with a name are drawn, and those with the same name look the same.

    Every joint starts at 0, which is how the robot stands. A motor pulls its joint to the angle it
    is told, in radians, and `ctrlrange` holds how far that can be.
    """
    if legs not in (2, 4, 6, 8):
        raise ValueError(f"legs can be 2, 4, 6 or 8, not {legs}")
    parts, reach = _person() if legs == 2 else _crawler(legs)
    stiff, most = (120, 80) if legs == 2 else (25, 12)
    motors = "".join(
        f'<position joint="{joint}" ctrlrange="-{far} {far}"/>' for joint, far in reach.items()
    )
    for joint, far in reach.items():
        parts = parts.replace(f'name="{joint}"', f'name="{joint}" range="-{far} {far}"')
    return f"""
    <mujoco>
      <compiler angle="radian"/>
      <option timestep="0.005" iterations="4" ls_iterations="8"/>
      <default>
        <joint damping="{stiff / 30}" armature="0.01" limited="true"/>
        <geom density="600" contype="1" conaffinity="0"/>
        <position kp="{stiff * strength}" forcerange="-{most * strength} {most * strength}"/>
      </default>
      <worldbody>
        <geom type="plane" size="0 0 1" contype="0" conaffinity="1" friction="1"/>
        {parts}
      </worldbody>
      <actuator>{motors}</actuator>
    </mujoco>"""


def _crawler(legs: int) -> tuple[str, dict[str, float]]:
    """A long body on 4, 6 or 8 legs, and how far each joint can turn."""
    pairs = legs // 2
    long = 0.2 + 0.05 * (pairs - 2)
    limbs, reach = "", dict[str, float]()
    for i in range(legs):
        x, side = long - 2 * long * (i // 2) / (pairs - 1), 1 if i % 2 else -1
        limbs += f"""
        <body pos="{x:.3f} {side * 0.13} 0">
          <joint name="side_{i}" axis="1 0 0"/>
          <joint name="hip_{i}" axis="0 1 0"/>
          <geom name="thigh_{i}" type="capsule" size="0.032"
                fromto="0 0 0 -0.1 {side * 0.02} -0.17"/>
          <body pos="-0.1 {side * 0.02} -0.17">
            <joint name="knee_{i}" axis="0 1 0"/>
            <geom name="shin_{i}" type="capsule" size="0.022" fromto="0 0 0 0.1 0 -0.16"/>
            <geom name="foot_{i}" type="sphere" size="0.034" pos="0.1 0 -0.16" friction="1.2"/>
          </body>
        </body>"""
        reach |= {f"side_{i}": 0.4, f"hip_{i}": 0.7, f"knee_{i}": 0.8}
    robot = f"""
      <body pos="0 0 0.36">
        <freejoint/>
        <geom name="walker" type="box" size="{long + 0.06:.3f} 0.09 0.05"/>
        <geom name="head" type="box" size="0.05 0.06 0.045" pos="{long + 0.11:.3f} 0 0.05"/>
        {limbs}
      </body>"""
    return robot, reach


def _person() -> tuple[str, dict[str, float]]:
    """An upright body on two legs, with arms to keep its balance."""
    limbs, reach = "", dict[str, float]()
    for i, side in enumerate((-1, 1)):
        limbs += f"""
        <body pos="0 {side * 0.09} 0">
          <joint name="twist_{i}" axis="0 0 1"/>
          <joint name="side_{i}" axis="1 0 0"/>
          <joint name="hip_{i}" axis="0 1 0"/>
          <geom name="thigh_{i}" type="capsule" size="0.05" fromto="0 0 -0.04 0.08 0 -0.34"/>
          <body pos="0.08 0 -0.34">
            <joint name="knee_{i}" axis="0 1 0"/>
            <geom name="shin_{i}" type="capsule" size="0.04" fromto="0 0 0 -0.08 0 -0.32"/>
            <body pos="-0.08 0 -0.34">
              <joint name="ankle_{i}" axis="0 1 0"/>
              <geom name="foot_{i}" type="box" size="0.11 0.045 0.02" pos="0.04 0 -0.03"
                    friction="1.2"/>
            </body>
          </body>
        </body>
        <body pos="0 {side * 0.17} 0.36">
          <joint name="shoulder_{i}" axis="0 1 0"/>
          <geom name="arm_{i}" type="capsule" size="0.032" fromto="0 0 0 -0.03 {side * 0.03} -0.2"/>
          <geom name="hand_{i}" type="capsule" size="0.028"
                fromto="-0.03 {side * 0.03} -0.2 0.12 {side * 0.03} -0.3"/>
        </body>"""
        reach |= {f"twist_{i}": 0.4, f"side_{i}": 0.3, f"hip_{i}": 0.9, f"knee_{i}": 0.9}
        reach |= {f"ankle_{i}": 0.5, f"shoulder_{i}": 0.9}
    robot = f"""
      <body pos="0 0 0.73">
        <freejoint/>
        <geom name="walker" type="box" size="0.07 0.12 0.16" pos="0 0 0.22"/>
        <geom name="waist" type="box" size="0.06 0.1 0.05" pos="0 0 0"/>
        <geom name="head" type="sphere" size="0.09" pos="0.01 0 0.5"/>
        {limbs}
      </body>"""
    return robot, reach


def _limbs(legs: int) -> dict[str, Limb]:
    """What a 3D model draws, if there is one: a person on two legs, or a beetle."""
    model = "robot" if legs == 2 else "crawler" if legs == 4 else f"crawler_{legs}"
    moving = ("thigh", "shin", "foot", "arm") if legs == 2 else ("thigh", "shin")
    pieces = [f"{piece}_{i}" for piece in moving for i in range(legs)]
    color: Color = "blue" if legs == 2 else "gold"
    return {
        "walker": Limb(model, "torso", color),
        **{piece: Limb(model, piece, color) for piece in pieces},
    }


@dataclass
class State:
    place: Tensor
    """The place of the robot, its rotation, and the angle of each joint."""
    speed: Tensor
    """How fast each of them changes."""
    action: Tensor
    """What the motors were told last."""
    flag_x: Tensor
    flag_y: Tensor
    flags: Tensor
    """How many were reached."""


class Walker(TickWorld[State]):
    def __init__(self, worlds: int, legs: int, strength: float, device: str) -> None:
        self.physics = Physics(body(legs, strength), worlds, device, SECOND, _limbs(legs))
        model = self.physics.model
        joints, self.high = int(model.nu), float(model.qpos0[2])
        walker = GroupSpec(
            slots=1,
            observation={
                "flag": Field((3,), meaning="which way it is, seen from the robot, and how far"),
                "balance": Field((10,), meaning="height, which way is up, speed, spin"),
                "joints": Field((2, joints), meaning="the angle of each, and how fast it turns"),
                "action": Field((joints,), meaning="what the motors were told last"),
            },
            action={"motors": Continuous(joints)},
            reward_terms=("closer", "flag", "fell", "effort"),
        )
        kinds = self.physics.kinds(
            {
                **{"walker": "white", "waist": "gray", "head": "red", "foot": "red"},
                **{"thigh": "gray", "shin": "white", "arm": "gray", "hand": "white"},
            }
        )
        pole = Shape("cylinder", (0.05, 1.0), (0.0, 0.0, 0.5))
        cloth = Shape("box", (0.36, 0.03, 0.24), (0.2, 0.0, 0.86))
        scene = SceneDescription(
            dimensions=3,
            seconds_per_tick=1 / SECOND,
            low=(-1.8, -1.8, 0.0),
            high=(1.8, 1.8, 1.0),
            follow="walker",
            kinds=(*kinds, Kind("flag", (pole, cloth), color="gold")),
            numbers=(Value("flags", 0, 10), Value("metres_per_second", 0, 2)),
        )
        # The GPU adds up in no fixed order, so there the last digits differ from time to time.
        exact = self.physics.device.type == "cpu"
        super().__init__(
            *(worlds, {"walker": walker}, scene),
            max_ticks=20 * SECOND,
            device=str(self.physics.device),
            repeatable=exact,
        )
        self.reach = torch.tensor(model.actuator_ctrlrange[:, 1].tolist(), device=self.device)
        self.joints = joints

    def start(self, dice: Dice) -> State:
        turn = dice.uniform(-math.pi, math.pi, 1)
        nothing = torch.zeros_like(turn)
        place = (
            *(nothing, nothing, nothing + self.high),
            *((turn / 2).cos(), nothing, nothing, (turn / 2).sin()),
            dice.uniform(-0.1, 0.1, self.joints),
        )
        flag_x, flag_y = self._flag(dice, nothing, nothing)
        return State(
            place=torch.cat(place, 1),
            speed=torch.zeros(self.num_worlds, 6 + self.joints, device=self.device),
            action=torch.zeros(self.num_worlds, self.joints, device=self.device),
            flag_x=flag_x,
            flag_y=flag_y,
            flags=nothing,
        )

    def _flag(self, dice: Dice, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """A place 2 to 4 metres away, but inside the field."""
        way, far = dice.uniform(-math.pi, math.pi, 1), dice.uniform(2, 4, 1)
        new_x, new_y = x + far * way.cos(), y + far * way.sin()
        # Towards the other side if it would be outside.
        new_x = torch.where(new_x.abs() > FIELD, x - far * way.cos(), new_x)
        new_y = torch.where(new_y.abs() > FIELD, y - far * way.sin(), new_y)
        return new_x, new_y

    def tick(self, s: State, act: Mapping[str, Tensors], dice: Dice) -> Happened:
        before = torch.hypot(s.flag_x - s.place[:, :1], s.flag_y - s.place[:, 1:2])
        action = act["walker"]["motors"][:, 0]
        moved = self.physics.step(s.place, s.speed, action * self.reach)
        s.place, s.speed = moved.place, moved.speed
        after = torch.hypot(s.flag_x - s.place[:, :1], s.flag_y - s.place[:, 1:2])

        got = after < FLAG
        new_x, new_y = self._flag(dice, s.place[:, :1], s.place[:, 1:2])
        s.flag_x, s.flag_y = torch.where(got, new_x, s.flag_x), torch.where(got, new_y, s.flag_y)
        s.flags = s.flags + got

        # Fallen over, or the belly on the ground.
        up = up_of(s.place[:, 3:7])[:, 2:]
        fell = (up < 0.5) | (s.place[:, 2:3] < 0.4 * self.high)

        jerk = (action - s.action).square().mean(1, keepdim=True)
        effort = action.square().mean(1, keepdim=True)
        s.action = action
        return Happened(
            reward={
                "walker": {
                    "closer": 2 * (before - after),
                    "flag": got.float(),
                    "fell": -2 * fell.float(),
                    # Small, but without it the robot trembles instead of walking.
                    "effort": -0.002 * jerk - 0.0005 * effort,
                }
            },
            over=fell[:, 0],
            events={"walker": {"flag": got, "fell": fell}},
            failed=moved.failed,
        )

    def see(self, s: State) -> Mapping[str, Tensors]:
        # Everything from the robot's own point of view, so that the direction does not matter.
        turned = s.place[:, 3:7]
        dx, dy = s.flag_x - s.place[:, :1], s.flag_y - s.place[:, 1:2]
        far = torch.hypot(dx, dy).clamp(min=0.01)
        way = torch.atan2(dy, dx) - heading_of(turned)
        balance = (
            s.place[:, 2:3] / self.high,
            up_of(turned),
            as_seen_by(turned, s.speed[:, :3]),
            s.speed[:, 3:6] / 5,
        )
        joints = torch.stack([s.place[:, 7:] / self.reach, s.speed[:, 6:] / 10], 1)
        return {
            "walker": {
                "flag": torch.cat([way.cos(), way.sin(), (far / 4).clamp(max=1)], 1)[:, None],
                "balance": torch.cat(balance, 1).clamp(-5, 5)[:, None],
                "joints": joints.clamp(-5, 5)[:, None],
                "action": s.action[:, None],
            }
        }

    def draw(self, s: State, world: int) -> Sequence[Body]:
        flag = Body("flag", int(s.flags[world]), float(s.flag_x[world]), 0, float(s.flag_y[world]))
        return [*self.physics.bodies(s.place[world]), flag]

    def numbers(self, s: State, world: int) -> Sequence[float]:
        return float(s.flags[world]), float(torch.hypot(s.speed[world, 0], s.speed[world, 1]))
