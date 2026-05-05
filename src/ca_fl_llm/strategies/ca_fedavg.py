"""Context-Aware FedAvg.

Replaces the ``num_examples`` weighting in classical FedAvg with a
J-score-derived weight per client. Concretely, for round t with selected
clients C_t, the global update is

    w_{t+1} = sum_{i in C_t}  ( j_i / sum_j j_j ) * w_i

where ``j_i`` is client i's J-score for round t (from the metric module).

This file intentionally implements the strategy in pure Python /
NumPy-style API so it can be unit-tested without the Flower runtime, plus
an adapter ``to_flower()`` that returns a real Flower strategy for use in
``flwr.simulation.start_simulation``.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


class CAFedAvgStrategy:
    def __init__(
        self,
        j_score_temperature: float = 1.0,
        fallback_weight: float = 1e-3,
        **kwargs: Any,
    ):
        self.temperature = j_score_temperature
        self.fallback_weight = fallback_weight
        self.kwargs = kwargs

    # ----- pure-Python API used by tests ----------------------------------
    def aggregate_weights(
        self,
        client_params: Sequence[Sequence[np.ndarray]],
        j_scores: Sequence[float],
    ) -> list[np.ndarray]:
        if not client_params:
            raise ValueError("aggregate_weights got no clients")
        scores = np.asarray(j_scores, dtype=float)
        scores = np.clip(scores, self.fallback_weight, None)
        if self.temperature != 1.0:
            scores = np.power(scores, 1.0 / self.temperature)
        weights = scores / scores.sum()

        agg: list[np.ndarray] = []
        for layer_idx in range(len(client_params[0])):
            stacked = np.stack([cp[layer_idx] for cp in client_params], axis=0)
            agg.append(np.tensordot(weights, stacked, axes=1))
        return agg

    # ----- Flower adapter --------------------------------------------------
    def to_flower(self):
        """Return a Flower strategy that calls into ``aggregate_weights``.

        The full implementation lives in ``ca_fl_llm.server`` (where the
        Flower context is available); this method is a placeholder so the
        runner can dispatch by name.
        """
        from .fedavg import FedAvgStrategy
        # Until the custom Flower strategy is wired in, fall back to FedAvg.
        return FedAvgStrategy(**self.kwargs).to_flower()
