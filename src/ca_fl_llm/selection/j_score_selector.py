from __future__ import annotations

import random
from typing import Mapping, Sequence

import numpy as np


class JScoreSelector:
    """Client selection by J-score utility.

    Two modes:
      - ``mode="topk"``      : deterministic top-k by J-score
      - ``mode="softmax"``   : sample without replacement weighted by
                                softmax(J-score / temperature)

    The ``softmax`` mode preserves exploration so under-served clients can
    still be picked, which matters for fairness.
    """

    def __init__(self, mode: str = "softmax", temperature: float = 0.5, seed: int = 0):
        if mode not in ("topk", "softmax"):
            raise ValueError(mode)
        self.mode = mode
        self.temperature = temperature
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)

    def select(
        self,
        client_ids: Sequence[str],
        k: int,
        j_scores: Mapping[str, float],
    ) -> list[str]:
        ids = list(client_ids)
        if k >= len(ids):
            return ids
        s = np.asarray([j_scores.get(c, 0.0) for c in ids], dtype=float)
        if self.mode == "topk":
            order = np.argsort(-s)
            return [ids[i] for i in order[:k]]
        # softmax sampling without replacement
        logits = s / max(self.temperature, 1e-6)
        logits = logits - logits.max()
        p = np.exp(logits)
        p = p / p.sum()
        chosen = self._np_rng.choice(len(ids), size=k, replace=False, p=p)
        return [ids[i] for i in chosen]
