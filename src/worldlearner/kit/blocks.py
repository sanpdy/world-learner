"""Rules that many worlds need, written for all worlds at once.

Copy one into your `world.py` if you want it to work differently: each stands on its own.
"""

import torch
from torch import Tensor


def nearest(
    count: int,
    x: Tensor,
    y: Tensor,
    of_x: Tensor,
    of_y: Tensor,
    wanted: Tensor,
    *about: Tensor,
    scale: float = 1.0,
) -> Tensor:
    """What everybody sees of the `count` nearest things: `[worlds, agents, count, 2 + about]`.

    First how far each is to the right and up, divided by `scale`, and then what `about` says of it.
    Agents stand at `x` and `y`, `[worlds, agents]`, and things at `of_x` and `of_y`,
    `[worlds, things]`. `wanted[..., agent, thing]` says who sees what: leave out yourself, the dead
    and what is of no use. Each of `about` is `[worlds, things]`. If there are fewer than `count`,
    the rest is 0.
    """
    right, up = of_x[:, None] - x[..., None], of_y[:, None] - y[..., None]
    far = torch.hypot(right, up).where(wanted, torch.inf)
    close, which = far.topk(min(count, far.shape[2]), dim=2, largest=False)
    parts = [right.gather(2, which) / scale, up.gather(2, which) / scale]
    parts += [value[:, None].expand_as(right).gather(2, which) for value in about]
    seen = torch.stack(parts, -1).where(close.isfinite()[..., None], 0)
    return torch.nn.functional.pad(seen, (0, 0, 0, count - seen.shape[2]))


def first_come(at: Tensor, wants: Tensor, things: int) -> Tensor:
    """Of all who want the same thing, one gets it: `[worlds, agents]`, true for that one.

    `at` is the number of the thing that each agent is after, from 0 to `things - 1`. Whoever has
    the lowest slot is first. To be fair instead, use `lucky`.
    """
    slot = torch.arange(at.shape[1], device=at.device).expand_as(at)
    return _least(at, wants, things, slot, at.shape[1])


def lucky(at: Tensor, wants: Tensor, things: int, luck: Tensor) -> Tensor:
    """Like `first_come`, but chance decides. `luck` is `dice.uniform(0, 1, agents)`."""
    order = luck.argsort(1).argsort(1)  # no two are the same
    return _least(at, wants, things, order, at.shape[1])


def _least(at: Tensor, wants: Tensor, things: int, order: Tensor, most: int) -> Tensor:
    best = torch.full((len(at), things), most, device=at.device, dtype=order.dtype)
    best = best.scatter_reduce(1, at, order.where(wants, most), "amin")
    return wants & (best.gather(1, at) == order)


def newcomers(wants: Tensor, free: Tensor) -> tuple[Tensor, Tensor]:
    """Give a free slot to each parent who wants a child, as long as there are any.

    Returns `(born, parent)`, both `[worlds, slots]`: in which slots somebody is born, and the slot
    of their parent. So a child starts beside its parent with
    `s.x = torch.where(born, s.x.gather(1, parent), s.x)`. Who had a child is
    `had(born, parent)`. A slot is free only if it was empty for a tick, so ask who was alive before
    the tick, and not after it.
    """
    # The first who wants one gets the first free slot, the second the second, and so on.
    place = torch.where(free, free.cumsum(1), 0)
    turn = torch.where(wants, wants.cumsum(1), -1)
    match = place[:, :, None] == turn[:, None]
    return match.any(2), match.long().argmax(2)


def had(born: Tensor, parent: Tensor) -> Tensor:
    """Who got a child, from what `newcomers` returned."""
    return torch.zeros_like(born, dtype=torch.long).scatter_add_(1, parent, born.long()) > 0


WAYS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1))
"""Steps on a board: stay, left, right, down, up, and then the four slanted ones."""


def stepped(x: Tensor, y: Tensor, way: Tensor, columns: int, rows: int) -> tuple[Tensor, Tensor]:
    """Where everybody is after a step in WAYS. Nobody leaves the board."""
    ways = torch.tensor(WAYS, device=x.device, dtype=x.dtype)[way]
    return (x + ways[..., 0]).clamp(0, columns - 1), (y + ways[..., 1]).clamp(0, rows - 1)
