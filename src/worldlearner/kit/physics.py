"""Bodies that move by the laws of physics, simulated with MuJoCo, for many worlds at once.

A body is described in MuJoCo's own XML format, https://mujoco.readthedocs.io/en/stable/XMLreference.html.
On the GPU it runs on MuJoCo Warp and on the CPU on MuJoCo itself. Both follow the same model, but
not digit for digit.
"""

import os
from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any, NamedTuple, cast

import numpy as np
import torch
from torch import Tensor

from worldlearner.scene import COVERED, Color, Form, Kind, Model, Shape

from .ticks import Body, best_device

try:
    # They do not say which types they use.
    mujoco: Any = import_module("mujoco")
    rollout: Any = import_module("mujoco.rollout")
except ModuleNotFoundError as error:
    raise LookupError("this world needs MuJoCo: uv sync --extra physics") from error

_FORMS: dict[int, Form] = {
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
}


ROOM = 2
"""How many times as much room for contacts as MuJoCo Warp takes by itself."""


class Moved(NamedTuple):
    place: Tensor
    """`[worlds, places]`: MuJoCo's qpos. A free body has x, y, z and its rotation, w first."""
    speed: Tensor
    """`[worlds, speeds]`: MuJoCo's qvel. A free body has its speed, and its spin as it sees it."""
    sensors: Tensor
    failed: Tensor
    """`[worlds]`: the numbers went out of hand, or there was no room for a contact."""


class Limb(NamedTuple):
    """A piece of a 3D model that moves with a body, if whoever watches has that model.

    The model has to stand like the robot at the beginning, with its pieces turning at the joints.
    """

    model: str
    part: str
    color: Color | None = None


class Physics:
    """One model, copied into every world. It remembers nothing: the state is what you pass in.

    `limbs` says what a 3D model draws in place of the geoms. Each belongs to the body that holds
    the geom of that name, and hides the other geoms of this body too.
    """

    def __init__(
        self,
        xml: str,
        worlds: int,
        device: str,
        ticks_per_second: float,
        limbs: Mapping[str, Limb] | None = None,
    ) -> None:
        self.model: Any = mujoco.MjModel.from_xml_string(xml)
        if self.model.na:
            raise ValueError("actuators with a memory of their own are not supported")
        self.repeats = max(1, round(1 / (ticks_per_second * self.model.opt.timestep)))
        """How many small steps the physics makes in each tick."""
        self.device = torch.device(best_device(device, worlds))
        self._data: Any = mujoco.MjData(self.model)
        self._limbs = {
            name: (int(self.model.geom(name).bodyid[0]), limb)
            for name, limb in (limbs or {}).items()
        }
        engine = _Gpu if self.device.type == "cuda" else _Cpu
        self._engine = engine(self.model, worlds, self.repeats, self.device)

    def step(self, place: Tensor, speed: Tensor, control: Tensor) -> Moved:
        """Move on by one tick, while the actuators get `control`, `[worlds, actuators]`."""
        place, speed, sensors, lost = self._engine.step(place, speed, control)
        numbers = torch.cat([place, speed], 1)
        failed = ~(numbers.isfinite() & (numbers.abs() < 1e4)).all(1) | lost
        place, speed, sensors = (v.masked_fill(failed[:, None], 0) for v in (place, speed, sensors))
        return Moved(place, speed, sensors, failed)

    def kinds(self, colors: Mapping[str, Color]) -> tuple[Kind, ...]:
        """What there is to draw: every geom with a name. leg_1 and leg_2 are both of kind leg."""
        found: dict[str, Kind] = {}
        mujoco.mj_resetData(self.model, self._data)
        mujoco.mj_kinematics(self.model, self._data)
        covered = {body: limb.model for body, limb in self._limbs.values()}
        for name, geom in self._geoms():
            form = _FORMS[int(self.model.geom_type[geom])]
            a, b, c = (round(float(v), 5) for v in self.model.geom_size[geom])
            size = {
                "sphere": (2 * a,),
                "capsule": (2 * a, 2 * (a + b)),
                "cylinder": (2 * a, 2 * b),
                "box": (2 * a, 2 * b, 2 * c),
            }[form]
            by = covered.get(int(self.model.geom_bodyid[geom]))
            model = Model(by, COVERED) if by else None
            kind = Kind(name, (Shape(form, size),), color=colors.get(name), model=model)
            if found.setdefault(name, kind) != kind:
                raise ValueError(f"the geoms called {name} must all have the same shape and size")
        for name, (body, limb) in self._limbs.items():
            x, y, z = cast("list[float]", self._data.xpos[body].tolist())
            model = Model(limb.model, limb.part, 1.0, at=(-x, -y, -z))
            found[f"{name}_limb"] = Kind(f"{name}_limb", color=limb.color, model=model)
        return tuple(found.values())

    def bodies(self, place: Tensor) -> list[Body]:
        """Where the geoms are, when one world is as in `place`, `[places]`."""
        self._data.qpos[:] = place.tolist()
        mujoco.mj_kinematics(self.model, self._data)
        count: dict[str, int] = {}
        bodies: list[Body] = []
        turned = np.zeros(4)
        for name, geom in self._geoms():
            number = count[name] = count.get(name, -1) + 1
            x, y, z = cast("list[float]", self._data.geom_xpos[geom].tolist())
            mujoco.mju_mat2Quat(turned, self._data.geom_xmat[geom])
            w, i, j, k = turned.tolist()
            bodies.append(Body(name, number, x, z, y, rotation=(w, i, j, k)))
        for name, (body, _) in self._limbs.items():
            x, y, z = cast("list[float]", self._data.xpos[body].tolist())
            w, i, j, k = cast("list[float]", self._data.xquat[body].tolist())
            bodies.append(Body(f"{name}_limb", 0, x, z, y, rotation=(w, i, j, k)))
        return bodies

    def _geoms(self) -> Sequence[tuple[str, int]]:
        named = [(str(self.model.geom(i).name), i) for i in range(self.model.ngeom)]
        return [
            (name.rstrip("0123456789").rstrip("_"), i)
            for name, i in named
            if name and int(self.model.geom_type[i]) in _FORMS
        ]


def as_seen_by(rotation: Tensor, direction: Tensor) -> Tensor:
    """A direction in the world, `[..., 3]`, from the point of view of a body with this rotation."""
    w, around = rotation[..., :1], -rotation[..., 1:]
    aside = 2 * torch.cross(around, direction, dim=-1)
    seen: Tensor = direction + w * aside + torch.cross(around, aside, dim=-1)
    return seen


def up_of(rotation: Tensor) -> Tensor:
    """Which way is up, as a body with this rotation sees it: `[..., 3]`. Upright is 0, 0, 1."""
    up = torch.zeros_like(rotation[..., 1:])
    up[..., 2] = 1
    return as_seen_by(rotation, up)


def heading_of(rotation: Tensor) -> Tensor:
    """The compass direction that a body faces, in radians: `[..., 1]`."""
    w, x, y, z = rotation[..., None].unbind(-2)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class _Cpu:
    def __init__(self, model: Any, worlds: int, repeats: int, device: torch.device) -> None:
        threads = min(worlds, 4, os.cpu_count() or 1) if worlds > 1 else 0
        # Otherwise MuJoCo puts everything back to the start when the numbers go out of hand, and
        # nobody would notice. MuJoCo Warp never does that, and does not know the flag.
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
        self._model, self._repeats = model, repeats
        self._data = [mujoco.MjData(model) for _ in range(max(1, threads))]
        self._rollout = rollout.Rollout(nthread=threads)

    def step(self, place: Tensor, speed: Tensor, control: Tensor) -> tuple[Tensor, ...]:
        q = place.shape[1]
        state = torch.cat([torch.zeros_like(place[:, :1]), place, speed], 1).double().numpy()
        held = control.double()[:, None].expand(-1, self._repeats, -1).contiguous().numpy()
        states, sensors = self._rollout.rollout(self._model, self._data, state, held)
        after = torch.from_numpy(np.asarray(states)[:, -1].copy()).float()
        sensed = torch.from_numpy(np.asarray(sensors)[:, -1].copy()).float()
        return (
            after[:, 1 : 1 + q],
            after[:, 1 + q :],
            sensed,
            torch.zeros(len(place), dtype=torch.bool),
        )


class _Gpu:
    def __init__(self, model: Any, worlds: int, repeats: int, device: torch.device) -> None:
        warp: Any = import_module("warp")
        warp.config.log_level = warp.LOG_WARNING  # or it prints about itself and every module
        warp.init()
        mujoco_warp: Any = import_module("mujoco_warp")
        self._warp = warp
        with warp.ScopedDevice(warp.device_from_torch(torch.zeros(0, device=device).device)):
            there: Any = mujoco_warp.put_model(model)
            there.opt.warn_overflow = 0  # stopping the solver early is routine
            # It guesses how many contacts and limits can push at once from a robot at rest. Several
            # that are tangled up need more.
            guess = mujoco_warp.make_data(model, nworld=1).njmax
            data: Any = mujoco_warp.make_data(model, nworld=worlds, njmax=ROOM * guess)
            with warp.ScopedCapture() as capture:
                for _ in range(repeats):
                    mujoco_warp.step(there, data)
        self._keep = there, data  # the recorded steps use their memory
        self._graph = capture.graph
        kinds = mujoco_warp.OverflowType
        self._full = int(kinds.NEFC | kinds.NJMAX_NNZ | kinds.BROADPHASE | kinds.NARROWPHASE)
        self._overflow = cast("Tensor", warp.to_torch(data.overflow))
        self._place, self._speed, self._control, self._warm, self._sensors = (
            cast("Tensor", warp.to_torch(v))
            for v in (data.qpos, data.qvel, data.ctrl, data.qacc_warmstart, data.sensordata)
        )

    def step(self, place: Tensor, speed: Tensor, control: Tensor) -> tuple[Tensor, ...]:
        self._place.copy_(place)
        self._speed.copy_(speed)
        self._control.copy_(control)
        self._warm.zero_()
        self._overflow.zero_()  # it only ever adds to them, so one failure would last for ever
        # In PyTorch's own queue, so that neither reads what the other has not finished.
        stream = self._warp.stream_from_torch(torch.cuda.current_stream(self._place.device))
        self._warp.capture_launch(self._graph, stream=stream)
        lost = (self._overflow & self._full) != 0
        return self._place.clone(), self._speed.clone(), self._sensors.clone(), lost
