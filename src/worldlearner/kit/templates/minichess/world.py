"""Chess on a small board. Take the king to win.

This file is the whole game, and it is yours to change:

    BACK, SIZE  the pieces in the back row, and how wide the board is
    make        the settings that can be changed without touching the code
    MiniChess   what the players see, can do and are rewarded for, and what there is to draw
    State       everything that changes during a game
    start       how a game begins
    tick        the rules, once for every move
    legal       which moves are allowed
    acting      whose turn it is
    see         what the player is told
    draw        where everything is on the board

`wl check` finds mistakes, `wl dev` shows the game while you edit it, and `wl train` teaches it.

One policy plays both sides and learns by playing against itself. So the board is always stored the
way the player to move sees it: own pieces are positive and start at the bottom, those of the other
are negative. After every move the board is turned around.

The pieces move as in chess, with these differences: there is no check, so watch your king. A pawn
always moves one square. In the last row it becomes a queen. There is no castling.

Hundreds of games run at once. Every tensor therefore starts with the dimension `worlds`. Write
rules for all games together: `torch.where(condition, a, b)`, not `if`. Random numbers come from
`dice`, never from `torch.rand`, so that games can be repeated.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

import torch
from torch import Tensor

from worldlearner.core import Discrete, Field, GroupSpec, Tensors
from worldlearner.kit.ticks import Body, Dice, Happened, TickWorld
from worldlearner.scene import Color, Kind, Model, SceneDescription, Shape, Value

PIECES = ("pawn", "knight", "bishop", "rook", "queen", "king")  # numbered from 1
PAWN, QUEEN, KING = 1, 5, 6
WORTH = (0.0, 1.0, 3.0, 3.0, 5.0, 9.0, 0.0)  # of an empty square, a pawn, a knight and so on
BACK = ("rook", "knight", "bishop", "queen", "king")
SIZE = len(BACK)
SQUARES = SIZE * SIZE
LONGEST = 100  # moves by both sides together, and then it is a draw

STRAIGHT = ((0, 1), (1, 0), (0, -1), (-1, 0))
SLANTED = ((1, 1), (1, -1), (-1, -1), (-1, 1))
LEAPS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
# In which directions each piece goes, and how many squares at most. Pawns have their own rules.
WAYS = {
    "knight": (LEAPS, 1),
    "bishop": (SLANTED, SIZE),
    "rook": (STRAIGHT, SIZE),
    "queen": (STRAIGHT + SLANTED, SIZE),
    "king": (STRAIGHT + SLANTED, 1),
}


def make(
    worlds: int, shuffled: bool = True, device: Literal["auto", "cpu", "cuda"] = "auto"
) -> "MiniChess":
    """Everything after `worlds` appears as a setting in the Studio.

    With `shuffled`, the pieces of the back row stand in a different order in every game.
    """
    return MiniChess(worlds, shuffled, device)


@dataclass
class State:
    board: Tensor
    """`[worlds, SQUARES]`: which piece is on each square. Row by row from the player's side."""
    who: Tensor
    """`[worlds, SQUARES]`: a number for each piece, so that it can be followed. -1 if empty."""
    turn: Tensor
    """`[worlds]`: 0 if white is to move and 1 if red is."""


def square(column: int, row: int) -> int:
    return row * SIZE + column


def name(at: int) -> str:
    return f"{chr(ord('a') + at % SIZE)}{at // SIZE + 1}"


class MiniChess(TickWorld[State]):
    def __init__(self, worlds: int, shuffled: bool, device: str) -> None:
        self.shuffled = shuffled
        # Every move that some piece could make on an empty board, as from and to.
        reach: dict[tuple[int, int], set[int]] = {}
        between: dict[tuple[int, int], list[int]] = {}
        for piece, (ways, most) in WAYS.items():
            for start in range(SQUARES):
                for right, up in ways:
                    passed: list[int] = []
                    for far in range(1, most + 1):
                        column, row = start % SIZE + far * right, start // SIZE + far * up
                        if not (0 <= column < SIZE and 0 <= row < SIZE):
                            break
                        move = start, square(column, row)
                        reach.setdefault(move, set()).add(PIECES.index(piece) + 1)
                        between[move] = list(passed)
                        passed.append(move[1])
        moves = sorted(reach)
        player = GroupSpec(
            slots=2,
            observation={
                "board": Field((SQUARES, 12), meaning="for each square: my and their pieces"),
                "left": Field((1,), meaning="how much of the longest game is left"),
            },
            action={"move": Discrete(tuple(f"{name(a)}-{name(b)}" for a, b in moves))},
            reward_terms=("win", "took"),
            rivals="win",
        )
        super().__init__(worlds, {"player": player}, _scene(), max_ticks=LONGEST, device=device)

        def tensor(values: object) -> Tensor:
            return torch.tensor(values, device=self.device)

        self.origin, self.target = tensor([a for a, _ in moves]), tensor([b for _, b in moves])
        self.can = tensor([[kind in reach[m] for m in moves] for kind in range(7)])
        self.passes = tensor([[s in between[m] for s in range(SQUARES)] for m in moves]).float()
        ahead = [(b // SIZE - a // SIZE, abs(b % SIZE - a % SIZE)) for a, b in moves]
        self.forward = tensor([a == (1, 0) for a in ahead])
        self.captures = tensor([a == (1, 1) for a in ahead])
        self.worth = tensor(WORTH)
        self.back = tensor([PIECES.index(piece) + 1 for piece in BACK])
        self.slot = torch.arange(2, device=self.device)

    def start(self, dice: Dice) -> State:
        order = dice.uniform(0, 1, SIZE).argsort(1)
        back = self.back[order] if self.shuffled else self.back.expand(self.num_worlds, -1)
        middle = torch.zeros(self.num_worlds, SQUARES - 4 * SIZE, device=self.device).long()
        pawns = torch.full_like(back, PAWN)
        board = torch.cat([back, pawns, middle, -pawns, -back], 1)
        numbers = torch.arange(SQUARES, device=self.device).expand_as(board)
        return State(board, numbers.where(board != 0, -1), torch.zeros_like(board[:, 0]))

    def _moves(self, board: Tensor) -> Tensor:
        """`[worlds, moves]`: what the player may do on this board."""
        mine, there = board[:, self.origin], board[:, self.target]
        clear = (board != 0).float() @ self.passes.T == 0
        pieces = self.can[mine.clamp(min=0), torch.arange(len(self.origin), device=self.device)]
        pawns = (self.forward & (there == 0)) | (self.captures & (there < 0))
        return (mine > 0) & (there <= 0) & torch.where(mine == PAWN, pawns, pieces & clear)

    def tick(self, s: State, act: Mapping[str, Tensors], dice: Dice) -> Happened:
        world = torch.arange(self.num_worlds, device=self.device)
        mover = self.slot == s.turn[:, None]
        move = act["player"]["move"][world, s.turn]
        a, b = self.origin[move], self.target[move]

        taken = -s.board[world, b]
        piece = s.board[world, a]
        piece = torch.where((piece == PAWN) & (b >= SQUARES - SIZE), QUEEN, piece)
        board, who = s.board.clone(), s.who.clone()
        board[world, b], board[world, a] = piece, 0
        who[world, b], who[world, a] = who[world, a], -1

        # Turn the board around, for the other player.
        s.board, s.who, s.turn = -board.flip(1), who.flip(1), 1 - s.turn
        won = taken == KING
        stuck = ~self._moves(s.board).any(1)  # nothing can move, and it is a draw

        # What one player gains, the other one loses.
        side = torch.where(mover, 1.0, -1.0)
        took = taken > 0
        return Happened(
            reward={
                "player": {
                    "win": side * won[:, None],
                    # A little for taking pieces, because at first nobody finds the king.
                    "took": side * 0.02 * self.worth[taken][:, None],
                }
            },
            over=won | stuck,
            events={"player": {"took": mover & took[:, None], "won": mover & won[:, None]}},
        )

    def legal(self, s: State) -> Mapping[str, Tensors]:
        return {"player": {"move": self._moves(s.board)[:, None].expand(-1, 2, -1)}}

    def acting(self, s: State) -> Mapping[str, Tensor]:
        return {"player": self.slot == s.turn[:, None]}

    def see(self, s: State) -> Mapping[str, Tensors]:
        kinds = torch.cat([torch.arange(1, 7), -torch.arange(1, 7)]).to(self.device)
        # The one who waits sees the board from the other side.
        mine = (s.board[:, :, None] == kinds).float()
        theirs = (-s.board.flip(1)[:, :, None] == kinds).float()
        moving = (self.slot == s.turn[:, None])[:, :, None, None]
        left = 1 - self.ticks[:, None, None] / LONGEST
        return {
            "player": {
                "board": torch.where(moving, mine[:, None], theirs[:, None]),
                "left": left.expand(-1, 2, -1),
            }
        }

    def draw(self, s: State, world: int) -> Sequence[Body]:
        board, who = s.board[world], s.who[world]
        red = bool(s.turn[world])
        if red:  # always drawn from the side of white
            board, who = -board.flip(0), who.flip(0)
        bodies = [Body("board", 0, 0, 0), Body("light_square", 0, 0, 0)]
        # A lamp beside the board, on the side of the player to move.
        side = SIZE / 2 + 0.6
        bodies.append(Body("player", int(red), side, 0.15, side - 1 if red else 1 - side))
        for at, piece in enumerate(cast("list[int]", board.tolist())):
            if piece:
                x, y = at % SIZE - (SIZE - 1) / 2, at // SIZE - (SIZE - 1) / 2
                kind = ("white_" if piece > 0 else "red_") + PIECES[abs(piece) - 1]
                bodies.append(Body(kind, int(who[at]), x, 0, y))
        return bodies

    def numbers(self, s: State, world: int) -> Sequence[float]:
        ahead = float((s.board[world].sign() * self.worth[s.board[world].abs()]).sum())
        return (-ahead if bool(s.turn[world]) else ahead,)


def _scene() -> SceneDescription:
    """The board and the pieces, built from simple shapes."""

    def at(z: float, x: float = 0.0) -> tuple[float, float, float]:
        return x, 0.0, z

    foot = Shape("cylinder", (0.62, 0.1), at(0.05))
    looks: dict[str, tuple[Shape, ...]] = {
        "pawn": (Shape("cylinder", (0.26, 0.36), at(0.24)), Shape("sphere", (0.32,), at(0.5))),
        "knight": (
            Shape("cylinder", (0.34, 0.36), at(0.24)),
            Shape("box", (0.24, 0.24, 0.42), at(0.58)),
            Shape("box", (0.4, 0.2, 0.2), at(0.66, 0.12)),
        ),
        "bishop": (
            Shape("cylinder", (0.26, 0.6), at(0.35)),
            Shape("capsule", (0.32, 0.5), at(0.72)),
            Shape("sphere", (0.12,), at(1.0)),
        ),
        "rook": (
            Shape("cylinder", (0.38, 0.5), at(0.3)),
            Shape("cylinder", (0.52, 0.2), at(0.62)),
        ),
        "queen": (
            Shape("cylinder", (0.3, 0.8), at(0.45)),
            Shape("cylinder", (0.5, 0.1), at(0.86)),
            Shape("sphere", (0.36,), at(1.02)),
        ),
        "king": (
            Shape("cylinder", (0.34, 0.9), at(0.5)),
            Shape("cylinder", (0.5, 0.1), at(0.96)),
            Shape("box", (0.1, 0.1, 0.4), at(1.2)),
            Shape("box", (0.3, 0.1, 0.1), at(1.24)),
        ),
    }
    middle = (SIZE - 1) / 2
    light = tuple(
        Shape("box", (0.98, 0.98, 0.04), (c - middle, r - middle, 0.0))
        for c in range(SIZE)
        for r in range(SIZE)
        if (c + r) % 2
    )
    half = math.pi / 2
    sides: tuple[tuple[str, Color, float], ...] = (("white", "white", half), ("red", "red", -half))
    kinds = [
        Kind("board", (Shape("box", (SIZE + 0.4, SIZE + 0.4, 0.2), at(-0.1)),), color="dark"),
        Kind("light_square", light, color="gray"),
        Kind("player", (Shape("sphere", (0.3,)),), color="gold"),
        *(
            Kind(f"{s}_{p}", (foot, *shapes), color=c, model=Model(f"chess_{p}", scale=1, turn=way))
            for s, c, way in sides
            for p, shapes in looks.items()
        ),
    ]
    edge = SIZE / 2 + 0.2
    return SceneDescription(
        dimensions=3,
        seconds_per_tick=0.8,
        low=(-edge, -edge, -0.2),
        high=(edge, edge, 1.4),
        kinds=tuple(kinds),
        numbers=(Value("white_is_ahead_by", -20, 20),),
    )
