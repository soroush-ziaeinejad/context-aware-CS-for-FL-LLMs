from __future__ import annotations

import random
from typing import Sequence


class RandomSelector:
    """Uniform-at-random client selection (FedAvg default)."""

    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)

    def select(self, client_ids: Sequence[str], k: int) -> list[str]:
        if k >= len(client_ids):
            return list(client_ids)
        return self._rng.sample(list(client_ids), k)
