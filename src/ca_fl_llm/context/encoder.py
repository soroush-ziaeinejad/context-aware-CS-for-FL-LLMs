"""Per-client context vector.

A client's *context* summarizes what makes the client different from others:
data signals (size, label entropy, domain), system signals (latency, memory,
bandwidth), and behavioral signals (response style, recent J-score history).

The encoder produces a fixed-length vector that downstream selectors and
adapters consume. This is intentionally framework-agnostic so it can be
called from a Flower client (`get_context`) and forwarded to the server.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class ClientContext:
    client_id: str
    # data signals
    num_examples: int = 0
    label_entropy: float = 0.0
    domain_id: int = 0
    seq_len_mean: float = 0.0
    # system signals
    compute_score: float = 1.0           # higher = faster
    bandwidth_score: float = 1.0
    # behavioral signals (running history)
    j_score_ema: float = 0.0
    rounds_seen: int = 0
    extras: dict = field(default_factory=dict)


class ContextEncoder:
    """Encodes a ClientContext into a fixed-length numeric vector.

    The encoding is deterministic and stateless so the server can reproduce
    it for every client every round.
    """

    feature_order: Sequence[str] = (
        "num_examples",
        "label_entropy",
        "domain_id",
        "seq_len_mean",
        "compute_score",
        "bandwidth_score",
        "j_score_ema",
        "rounds_seen",
    )

    def encode(self, ctx: ClientContext) -> np.ndarray:
        d = asdict(ctx)
        return np.asarray([float(d[k]) for k in self.feature_order], dtype=np.float32)

    @property
    def dim(self) -> int:
        return len(self.feature_order)
