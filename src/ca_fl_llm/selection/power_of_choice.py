from __future__ import annotations

import random
from typing import Mapping, Sequence


class PowerOfChoiceSelector:
    """Power-of-Choice (Cho et al., 2020).

    Sample ``d`` candidates uniformly, then keep the top-k by a scalar
    *priority* (typically local loss). With ``priority="loss"`` higher loss
    is better; with ``priority="j_score"`` higher J-score is better.
    """

    def __init__(self, d: int = 10, seed: int = 0, higher_is_better: bool = True):
        self.d = d
        self.higher_is_better = higher_is_better
        self._rng = random.Random(seed)

    def select(
        self,
        client_ids: Sequence[str],
        k: int,
        scores: Mapping[str, float],
    ) -> list[str]:
        d = min(self.d, len(client_ids))
        candidates = self._rng.sample(list(client_ids), d)
        candidates.sort(key=lambda c: scores.get(c, 0.0), reverse=self.higher_is_better)
        return candidates[:k]
