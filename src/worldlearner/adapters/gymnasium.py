"""Single-agent environments from Gymnasium, run one after another on the CPU."""

from collections.abc import Mapping, Sequence
from typing import Any, cast

import gymnasium
import numpy as np
import torch
from gymnasium import spaces
from torch import Tensor

from worldlearner.core import (
    Continuous,
    Discrete,
    EnvSpec,
    Field,
    GroupSpec,
    Outcome,
    Ready,
    Step,
    Tensors,
    environment,
)
from worldlearner.scene import SceneFrame, SceneSource

from .gymnasium_scenes import Drawing, drawing

type Array = np.ndarray[Any, Any]


@environment
def gym(worlds: int, id: str, **settings: Any) -> "GymEnv":
    """`id` is a name registered with Gymnasium, such as CartPole-v1."""
    return GymEnv([gymnasium.make(id, **settings) for _ in range(worlds)])


class GymEnv:
    """One group, "agent", with one slot. Observations and actions keep Gymnasium's units."""

    def __init__(self, envs: list[gymnasium.Env[Any, Any]]) -> None:
        self._envs = envs
        self.num_worlds, self.device = len(envs), torch.device("cpu")
        first = envs[0]
        about = first.spec
        self._space = first.observation_space
        self._first_situation = int(getattr(first.observation_space, "start", 0))
        self._discrete = isinstance(first.action_space, spaces.Discrete)
        self._first_action = int(getattr(first.action_space, "start", 0))
        group = GroupSpec(1, {"observation": _field(self._space)}, {"action": _part(first)})
        self._shape = group.observation["observation"].shape
        self._dtype = _numpy_dtype(group.observation["observation"].dtype)
        self.spec = EnvSpec(
            about.id if about else type(first.unwrapped).__name__,
            {"agent": group},
            max_ticks=about.max_episode_steps if about else None,
            determinism=0 if about is None or about.nondeterministic else 1,
        )
        drawings = [d for env in envs if (d := drawing(env.unwrapped))]
        self._scene = _GymScene(drawings) if drawings else None

    def scene(self) -> SceneSource | None:
        return self._scene

    def reset(self, seeds: Tensor) -> Mapping[str, Ready]:
        self._ticks = np.zeros(self.num_worlds, np.int64)
        self._episode = np.zeros(self.num_worlds, np.int64)
        seen = self._blank()
        for world, env in enumerate(self._envs):
            seen[world, 0] = self._observed(env.reset(seed=int(seeds[world]))[0])
        if self._scene:
            self._scene.clear()
            self._scene.show(self._episode, self._ticks)
        return self._ready(seen, np.ones(self.num_worlds, np.bool_))

    def step(self, actions: Mapping[str, Tensors]) -> Step:
        chosen = actions["agent"]["action"].cpu().numpy()[:, 0]
        occupant = self._episode.copy()
        successor = self._blank()
        reward = np.zeros((self.num_worlds, 1), np.float32)
        terminated, truncated = (np.zeros((self.num_worlds, 1), np.bool_) for _ in range(2))
        for world, env in enumerate(self._envs):
            action = int(chosen[world]) + self._first_action if self._discrete else chosen[world]
            seen, earned, terminated[world], truncated[world], _ = env.step(action)
            successor[world, 0] = self._observed(seen)
            reward[world] = earned
        ended = (terminated | truncated)[:, 0]
        self._ticks += 1
        if self._scene:
            self._scene.clear()
            self._scene.show(self._episode, self._ticks, ended)
        self._ticks[ended] = 0
        self._episode[ended] += 1
        now = successor
        if ended.any():
            now = successor.copy()
            for world in np.flatnonzero(ended):
                now[world, 0] = self._observed(self._envs[world].reset()[0])
            if self._scene:
                self._scene.show(self._episode, self._ticks, only=ended)
        earned = torch.from_numpy(reward)
        outcome = Outcome(
            torch.from_numpy(occupant)[:, None],
            earned,
            earned[..., None],
            torch.from_numpy(terminated),
            torch.from_numpy(truncated),
            {"observation": torch.from_numpy(successor)},
            torch.ones(self.num_worlds, 1, dtype=torch.bool),
        )
        return Step(
            {"agent": outcome},
            self._ready(now, ended),
            torch.from_numpy(ended.copy()),
            torch.zeros(self.num_worlds, dtype=torch.int64),
            torch.from_numpy(self._ticks.copy()),
        )

    def close(self) -> None:
        for env in self._envs:
            env.close()

    def _blank(self) -> Array:
        return np.zeros((self.num_worlds, 1, *self._shape), self._dtype)

    def _observed(self, raw: Any) -> Any:
        if isinstance(self._space, spaces.Discrete):  # a number that names a situation
            seen = np.zeros(self._shape, self._dtype)
            seen[int(raw) - self._first_situation] = 1
            return seen
        return raw

    def _ready(self, seen: Array, first: Array) -> dict[str, Ready]:
        here = torch.ones(self.num_worlds, 1, dtype=torch.bool)
        who = torch.from_numpy(self._episode.copy())[:, None]
        observation = {"observation": torch.from_numpy(seen)}
        return {"agent": Ready(observation, here, who, torch.from_numpy(first.copy())[:, None])}


class _GymScene:
    def __init__(self, drawings: list[Drawing]) -> None:
        self.description = drawings[0].description
        self._drawings = drawings
        self._watched: list[int] = []
        self._frames: list[tuple[int, SceneFrame]] = []

    def watch(self, worlds: Sequence[int]) -> None:
        self._watched = sorted(set(worlds))

    def frames(self) -> list[tuple[int, SceneFrame]]:
        return self._frames

    def clear(self) -> None:
        self._frames = []

    def show(
        self, episode: Array, tick: Array, final: Array | None = None, only: Array | None = None
    ) -> None:
        for world in self._watched:
            if only is None or only[world]:
                last = final is not None and bool(final[world])
                frame = self._drawings[world].draw(int(episode[world]), int(tick[world]), last)
                self._frames.append((world, frame))


def _numpy_dtype(dtype: torch.dtype) -> Any:
    return torch.empty(0, dtype=dtype).numpy().dtype


def _bounds(space: spaces.Box[Any]) -> tuple[Array, Array]:
    return cast("Array", space.low), cast("Array", space.high)


def _field(space: spaces.Space[Any]) -> Field:
    if isinstance(space, spaces.Discrete):
        return Field((int(space.n),), low=0, high=1, meaning="1 at the current situation")
    if isinstance(space, spaces.Box):
        low, high = _bounds(cast("spaces.Box[Any]", space))
        kind = torch.uint8 if low.dtype == np.uint8 else torch.float32
        return Field(low.shape, kind, float(low.min()), float(high.max()))
    raise TypeError(f"observations of this kind are not supported yet: {space}")


def _part(env: gymnasium.Env[Any, Any]) -> Discrete | Continuous:
    space = env.action_space
    if isinstance(space, spaces.Discrete):
        return Discrete(tuple(str(i) for i in range(int(space.n))))
    if isinstance(space, spaces.Box) and len(space.shape) == 1:
        space = cast("spaces.Box[Any]", space)
        low, high = _bounds(space)
        if (low == low[0]).all() and (high == high[0]).all() and np.isfinite([low, high]).all():
            return Continuous(space.shape[0], float(low[0]), float(high[0]))
        raise TypeError(
            "every element of a continuous action needs the same finite bounds. "
            "Wrap the environment in gymnasium.wrappers.RescaleAction"
        )
    raise TypeError(f"actions of this kind are not supported yet: {env.action_space}")
