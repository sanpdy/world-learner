"""Seeds for separate purposes, so that using one never changes another."""

import zlib

import numpy as np
import torch
from torch import Tensor


def seeds(seed: int, purpose: str, count: int, attempt: int = 0) -> Tensor:
    """`count` int64 seeds. The first ones are the same whatever the count is."""
    source = np.random.SeedSequence([seed, attempt, zlib.crc32(purpose.encode())])
    return torch.from_numpy((source.generate_state(count, np.uint64) >> 1).astype(np.int64))
