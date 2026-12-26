"""What a square of the island can be, and how an island is made."""

import torch
from torch import Tensor
from torch.nn import functional as F

from worldlearner.kit.ticks import Dice

GROUND = (  # name, color and height
    ("deep sea", "#274d7a", -2),
    ("sea", "#356a9c", -1),
    ("beach", "#dcc489", 0),
    ("grass", "#7fa650", 1),
    ("meadow", "#93b558", 1),
    ("forest", "#5f8c48", 1),
    ("steppe", "#c2ac62", 1),
    ("tundra", "#dfe5e6", 1),
    ("hills", "#8b8a72", 2),
    ("mountain", "#77727c", 3),
    ("peak", "#ecebf0", 4),
    ("path", "#b59a68", 1),  # only drawn, where many people walk
)
DEEP, SEA, BEACH, GRASS, MEADOW, FOREST, STEPPE, TUNDRA, HILLS, MOUNTAIN, PEAK, PATH = range(12)

(NOTHING, TREE, STUMP, BUSH, BARE, ROCK, ORE, PLOWED, GREEN, RIPE) = range(10)
(HOUSE, HALL, SCHOOL, TOWER, RUIN) = range(10, 15)


def smooth(dice: Dice, shape: tuple[int, int], rows: int, columns: int) -> Tensor:
    """Hills and valleys from 0 to 1, `[worlds, *shape]`. More rows make them smaller."""
    coarse = dice.uniform(0, 1, rows, columns)[:, None]
    return F.interpolate(coarse, shape, mode="bicubic", align_corners=True)[:, 0]


def island(dice: Dice, shape: tuple[int, int], device: torch.device) -> Tensor:
    """The ground, `[worlds, squares]`."""
    across = torch.linspace(-1, 1, shape[1], device=device)[None, None]
    along = torch.linspace(-1, 1, shape[0], device=device)[None, :, None]
    height = 0.52 * smooth(dice, shape, 4, 6) + 0.3 * smooth(dice, shape, 8, 12)
    height = height + 0.13 * smooth(dice, shape, 15, 24) + 0.05 * smooth(dice, shape, 30, 48)
    rim = torch.maximum(across.abs(), along.abs())
    height = height + 0.13 - 0.75 * (rim - 0.62).clamp(min=0) / 0.38
    wet = 0.7 * smooth(dice, shape, 4, 7) + 0.3 * smooth(dice, shape, 12, 18)
    warm = 0.5 - 0.5 * along + 0.5 * (smooth(dice, shape, 4, 6) - 0.5)

    ground = torch.full_like(height, GRASS, dtype=torch.int64)
    ground = torch.where(wet > 0.48, MEADOW, ground)
    ground = torch.where(wet > 0.58, FOREST, ground)
    ground = torch.where((warm > 0.72) & (wet < 0.55), STEPPE, ground)
    ground = torch.where(warm < 0.2, TUNDRA, ground)
    for low, what in ((0.71, HILLS), (0.78, MOUNTAIN), (0.86, PEAK)):
        ground = torch.where(height > low, what, ground)
    for high, what in ((0.44, BEACH), (0.41, SEA), (0.3, DEEP)):
        ground = torch.where(height < high, what, ground)
    return ground.flatten(1)


def plants(dice: Dice, ground: Tensor, shape: tuple[int, int]) -> Tensor:
    """Trees, berries, rocks and ore on fresh ground, `[worlds, squares]`."""
    luck, woods = dice.uniform(0, 1, ground.shape[1]), smooth(dice, shape, 10, 16).flatten(1)
    soil = (ground >= GRASS) & (ground <= HILLS)
    dense = torch.where(ground == FOREST, 0.5, 0.05) + 0.25 * (woods > 0.6)
    dense = torch.where(ground == TUNDRA, 0.12, torch.where(ground == STEPPE, 0.03, dense))
    thing = torch.where(soil & (luck < dense), TREE, torch.zeros_like(ground))
    good = (ground == GRASS) | (ground == MEADOW)
    thing = torch.where(good & (luck > 0.95), BUSH, thing)
    thing = torch.where((ground == HILLS) & (luck > 0.6), ORE, thing)
    thing = torch.where((ground == HILLS) & (luck > 0.7), ROCK, thing)
    return torch.where(soil & (luck > 0.55) & (luck < 0.562), ROCK, thing)
