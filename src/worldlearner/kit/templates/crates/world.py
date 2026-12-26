"""A puzzle: push every crate onto a mark. There are thousands of levels, and each can be solved.

This file is the whole game, and it is yours to change:

    make    the settings that can be changed without touching the code
    Crates  what the player sees, can do and is rewarded for, and what there is to draw
    State   everything that changes while a level is played
    levels  how new puzzles are made
    start   how an episode begins
    tick    the rules, once for every move
    see     what the player is told
    draw    where everything is on the board

`wl check` finds mistakes, `wl dev` shows the game while you edit it, and `wl train` teaches it.

Crates can only be pushed, one at a time, and never pulled. So a crate in a corner is stuck for
good, and the player has to think ahead.

Many levels are played at once. Every tensor therefore starts with the dimension `worlds`. A square
of the board is one number: row times size plus column. Write rules for all levels together:
`torch.where(condition, a, b)`, not `if`.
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

SECOND = 6  # moves
WAYS = {"up": (1, 0), "down": (-1, 0), "left": (0, -1), "right": (0, 1)}  # rows and columns
BOARDS = 40_000  # with 10 levels on each. With too few, they are learned by heart
BACKWARDS = 300  # how many moves away from the solution the first level is made


def make(
    worlds: int,
    size: Annotated[int, Between(4, 12)] = 7,
    crates: Annotated[int, Between(1, 6)] = 2,
    walls: Annotated[float, Between(0, 0.3)] = 0.12,
    moves: Annotated[int, Between(1, 1000)] = 60,
    collection: Annotated[int, Between(0, 1000000)] = 0,
    device: Literal["auto", "cpu", "cuda"] = "auto",
) -> "Crates":
    """Everything after `worlds` appears as a setting in the Studio.

    `size` is that of the board, `walls` the part of it that is blocked, and `moves` how many the
    player has. Another number for `collection` gives other levels.
    """
    return Crates(worlds, size, crates, walls, moves, collection, device)


@dataclass
class State:
    wall: Tensor
    """`[worlds, squares]`"""
    mark: Tensor
    """`[worlds, squares]`"""
    crate: Tensor
    """`[worlds, crates]`: the square that each one is on."""
    player: Tensor
    """`[worlds, 1]`: the square."""
    facing: Tensor
    """`[worlds, 1]`: the last way it went."""


class Crates(TickWorld[State]):
    def __init__(
        self,
        worlds: int,
        size: int,
        crates: int,
        walls: float,
        moves: int,
        collection: int,
        device: str,
    ) -> None:
        self.size, self.crates = size, crates
        player = GroupSpec(
            slots=1,
            observation={
                "board": Field((4, size, size), meaning="walls, marks, crates and me, 1 if there")
            },
            action={"move": Discrete(tuple(WAYS))},
            reward_terms=("solved", "placed", "closer", "slow"),
        )
        wide = size / 2
        scene = SceneDescription(
            dimensions=3,
            seconds_per_tick=1 / SECOND,
            low=(-wide, -wide, 0.0),
            high=(wide, wide, 0.8),
            seen_from="above",
            kinds=(
                Kind("board", (Shape("box", (size, size, 0.1), (0, 0, -0.05)),), color="dark"),
                Kind(
                    "wall",
                    (Shape("box", (0.98, 0.98, 0.5), (0, 0, 0.25)),),
                    color="gray",
                    model=Model("wall"),
                ),
                Kind("mark", (Shape("box", (0.62, 0.62, 0.03), (0, 0, 0.015)),), color="gold"),
                Kind(
                    "crate",
                    (Shape("box", (0.76, 0.76, 0.6), (0, 0, 0.3)),),
                    color="orange",
                    model=Model("crate", scale=0.92),
                ),
                Kind(
                    "placed",
                    (Shape("box", (0.76, 0.76, 0.6), (0, 0, 0.3)),),
                    color="green",
                    model=Model("crate", scale=0.92),
                ),
                Kind(
                    "player",
                    (
                        Shape("capsule", (0.5, 0.75), (0.0, 0.0, 0.4)),
                        Shape("box", (0.2, 0.3, 0.12), (0.2, 0.0, 0.55)),
                    ),
                    color="blue",
                    model=Model("person"),
                ),
            ),
            numbers=(Value("placed", 0, crates),),
        )
        super().__init__(worlds, {"player": player}, scene, max_ticks=moves, device=device)
        rows, columns = zip(*WAYS.values(), strict=True)
        self.rows = torch.tensor(rows, device=self.device)
        self.columns = torch.tensor(columns, device=self.device)
        self.turns = [math.atan2(row, column) for row, column in WAYS.values()]
        self.collection = self.levels(walls, collection)

    def levels(self, walls: float, collection: int) -> State:
        """Make many puzzles, by going backwards from the solution.

        A player who walks away from a crate and pulls it along does the opposite of pushing it. So
        whatever this leads to can be solved, by doing the opposite in the opposite order.
        """
        squares = self.size**2
        key = torch.arange(BOARDS, device=self.device) + collection * BOARDS
        dice = Dice(key, torch.zeros_like(key), torch.zeros_like(key))
        wall = dice.uniform(0, 1, squares) < walls
        # The crates begin on the marks, on different squares without a wall, like the player.
        order = (dice.uniform(0, 1, squares) + wall).argsort(1)
        crate, player = order[:, : self.crates], order[:, self.crates : self.crates + 1]
        mark = torch.zeros_like(wall).scatter(1, crate, 1)
        made: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        for move in range(1, BACKWARDS + 150):
            way = dice.whole(4, 1)
            to, inside = self._next(player, way)
            goes = inside & ~wall.gather(1, to) & (crate != to).all(1, keepdim=True)
            behind, there = self._next(player, _back(way))
            crate = torch.where(goes & there & (crate == behind), player, crate)
            player = torch.where(goes, to, player)
            if move >= BACKWARDS and move % 15 == 0:
                # Only those with something to do for every crate.
                hard = ~mark.gather(1, crate).any(1)
                made.append((wall[hard], mark[hard], crate[hard], player[hard]))
        wall, mark, crate, player = (torch.cat(part) for part in zip(*made, strict=True))
        if not len(player):
            raise ValueError("there is no room for a puzzle: use fewer walls or a larger size")
        return State(wall, mark, crate, player, torch.zeros_like(player))

    def _next(self, square: Tensor, way: Tensor) -> tuple[Tensor, Tensor]:
        """The square one step further, and whether there is one. If not, it is the same one."""
        row, column = square // self.size + self.rows[way], square % self.size + self.columns[way]
        inside = (row >= 0) & (row < self.size) & (column >= 0) & (column < self.size)
        return torch.where(inside, row * self.size + column, square), inside

    def start(self, dice: Dice) -> State:
        level, all_ = dice.whole(len(self.collection.wall)), self.collection
        return State(
            all_.wall[level],
            all_.mark[level],
            all_.crate[level],
            all_.player[level],
            all_.facing[level],
        )

    def _step(self, s: State, way: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Where a step leads the player and the crates, and whether it is possible."""
        to, inside = self._next(s.player, way)
        beyond, further = self._next(to, way)
        pushed = s.crate == to
        pushes = pushed.any(1, keepdim=True)
        stuck = ~further | s.wall.gather(1, beyond) | (s.crate == beyond).any(1, keepdim=True)
        possible = inside & ~s.wall.gather(1, to) & ~(pushes & stuck)
        return to, torch.where(pushed, beyond, s.crate), possible

    def legal(self, s: State) -> Mapping[str, Tensors]:
        ways = [self._step(s, torch.full_like(s.player, way))[2] for way in range(len(WAYS))]
        can = torch.stack(ways, -1)
        # Somebody who is walled in may try, and stays where they are.
        return {"player": {"move": can | ~can.any(-1, keepdim=True)}}

    def _on_marks(self, s: State) -> Tensor:
        return s.mark.gather(1, s.crate).sum(1, keepdim=True)

    def _far(self, s: State) -> Tensor:
        """How far the crates are from the nearest marks, all together."""
        squares = torch.arange(self.size**2, device=self.device)
        rows = (s.crate[..., None] // self.size - squares // self.size).abs()
        columns = (s.crate[..., None] % self.size - squares % self.size).abs()
        far = (rows + columns).where(s.mark[:, None], 2 * self.size)
        return far.amin(-1).sum(1, keepdim=True).float()

    def tick(self, s: State, act: Mapping[str, Tensors], dice: Dice) -> Happened:
        way, before, far = act["player"]["move"], self._on_marks(s), self._far(s)
        to, crate, possible = self._step(s, way)
        s.crate = torch.where(possible, crate, s.crate)
        s.player = torch.where(possible, to, s.player)
        s.facing = way
        now = self._on_marks(s)
        solved = now == self.crates
        return Happened(
            reward={
                "player": {
                    "solved": 2 * solved.float(),
                    "placed": 0.3 * (now - before).float(),
                    "closer": 0.05 * (far - self._far(s)),
                    "slow": torch.full_like(s.player, -0.01, dtype=torch.float32),
                }
            },
            over=solved[:, 0],
            events={"player": {"placed": now > before, "solved": solved}},
        )

    def see(self, s: State) -> Mapping[str, Tensors]:
        empty = torch.zeros_like(s.wall)
        layers = s.wall, s.mark, empty.scatter(1, s.crate, 1), empty.scatter(1, s.player, 1)
        board = torch.stack(layers, 1).float()
        return {"player": {"board": board.view(-1, 1, 4, self.size, self.size)}}

    def draw(self, s: State, world: int) -> Sequence[Body]:
        def place(square: int) -> tuple[float, float]:
            middle = (self.size - 1) / 2
            return square % self.size - middle, square // self.size - middle

        def bodies(kind: str, squares: Sequence[int], turn: float = 0.0) -> list[Body]:
            spots = [place(square) for square in squares]
            return [Body(kind, i, x, 0.0, y, turn) for i, (x, y) in enumerate(spots)]

        crates = [int(square) for square in s.crate[world]]
        done = [bool(s.mark[world, square]) for square in crates]
        drawn = [
            Body("placed" if there else "crate", i, place(square)[0], 0.0, place(square)[1])
            for i, (square, there) in enumerate(zip(crates, done, strict=True))
        ]
        walls = [int(i) for i in s.wall[world].nonzero()[:, 0]]
        marks = [int(i) for i in s.mark[world].nonzero()[:, 0]]
        turn = self.turns[int(s.facing[world, 0])]
        return [
            Body("board", 0, 0, 0),
            *bodies("wall", walls),
            *bodies("mark", marks),
            *drawn,
            *bodies("player", [int(s.player[world, 0])], turn),
        ]

    def numbers(self, s: State, world: int) -> Sequence[float]:
        return (float(self._on_marks(s)[world, 0]),)


def _back(way: Tensor) -> Tensor:
    """The opposite way: up and down are 0 and 1, left and right are 2 and 3."""
    return way ^ 1
