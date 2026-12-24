"""Pictures for Gymnasium environments, which otherwise only know how to draw pixels."""

import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np
from gymnasium.envs.classic_control.cartpole import CartPoleEnv

from worldlearner.scene import Kind, SceneDescription, SceneFrame, Shape, Value


class Drawing(NamedTuple):
    description: SceneDescription
    draw: Callable[[int, int, bool], SceneFrame]
    """Shows the present state, given the episode, the tick and whether it is the final one."""


def drawing(env: object) -> Drawing | None:
    """How to show an unwrapped environment. None if nobody has written that down."""
    return _cartpole(env) if isinstance(env, CartPoleEnv) else None


def _cartpole(env: CartPoleEnv) -> Drawing:
    edge, pole, thick = float(env.x_threshold), 2 * float(env.length), 0.1
    limit = float(env.theta_threshold_radians)
    description = SceneDescription(
        dimensions=2,
        seconds_per_tick=float(env.tau),
        low=(-edge, 0.0, 0.0),
        high=(edge, 0.0, 1.6),
        kinds=(
            Kind("track", (Shape("box", (2 * edge, 0.1, 0.02)),)),
            Kind("cart", (Shape("box", (0.5, 0.3, 0.3)),)),
            Kind(
                "pole",
                (Shape("capsule", (thick, pole), (0.0, 0.0, pole / 2)),),
                (Value("lean", -limit, limit),),
            ),
        ),
    )
    track, cart, hinge = 0.0, 0.16, 0.31

    def draw(episode: int, tick: int, final: bool) -> SceneFrame:
        state: Any = env.state
        x, lean = float(state[0]), float(state[2])
        # Leaning to the right is a turn about the y axis.
        turned = (math.cos(lean / 2), 0.0, math.sin(lean / 2), 0.0)
        upright = (1.0, 0.0, 0.0, 0.0)
        return SceneFrame(
            episode,
            tick,
            entity=np.arange(3, dtype=np.int32),
            kind=np.arange(3, dtype=np.int32),
            position=_floats([(0.0, 0.0, track), (x, 0.0, cart), (x, 0.0, hinge)]),
            rotation=_floats([upright, upright, turned]),
            values=_floats([(0.0,), (0.0,), (lean,)]),
            numbers=_floats([]),
            final=final,
        )

    return Drawing(description, draw)


def _floats(rows: Sequence[Any]) -> np.ndarray[Any, np.dtype[np.float32]]:
    return np.array(rows, np.float32)
