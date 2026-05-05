"""J-score metric.

This is the FL/LLM generalization of the J-score introduced in our prior work.
The score is a *weighted, normalized aggregate* of per-client performance,
fairness, and cost signals. It is used both as:

  (a) an evaluation metric reported per round and globally, and
  (b) a per-client utility used by the J-score-based client selector
      (see ca_fl_llm.selection.j_score_selector).

The exact functional form below is a reasonable default; the experiments
override the weights and component definitions via config.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np


@dataclass
class JScoreWeights:
    accuracy: float = 0.5
    fairness: float = 0.3
    cost: float = 0.2

    def normalized(self) -> "JScoreWeights":
        s = self.accuracy + self.fairness + self.cost
        if s <= 0:
            raise ValueError("J-score weights must sum to a positive number.")
        return JScoreWeights(self.accuracy / s, self.fairness / s, self.cost / s)


@dataclass
class JScore:
    """Configurable J-score evaluator.

    Components are expected in [0, 1]:
      - accuracy : task quality (e.g. ROUGE-L, accuracy, exact match)
      - fairness : 1 - normalized variance across clients (higher = fairer)
      - cost     : 1 - normalized resource usage (higher = cheaper)
    """

    weights: JScoreWeights = field(default_factory=JScoreWeights)

    def per_client(
        self,
        accuracy: float,
        fairness: float,
        cost: float,
    ) -> float:
        w = self.weights.normalized()
        return float(
            w.accuracy * accuracy + w.fairness * fairness + w.cost * cost
        )

    def aggregate(
        self,
        client_metrics: Iterable[Mapping[str, float]],
    ) -> float:
        """Aggregate J-score across clients.

        ``client_metrics`` is an iterable of dicts with keys
        ``accuracy``, ``fairness``, ``cost`` already in [0, 1].
        """
        scores = [
            self.per_client(m["accuracy"], m["fairness"], m["cost"])
            for m in client_metrics
        ]
        if not scores:
            return 0.0
        return float(np.mean(scores))


def j_score(
    accuracies: Iterable[float],
    costs: Iterable[float],
    weights: JScoreWeights | None = None,
) -> float:
    """Convenience function. Computes J-score from per-client accuracy and cost.

    Fairness is derived as 1 - normalized std-dev of accuracies.
    """
    accs = np.asarray(list(accuracies), dtype=float)
    cs = np.asarray(list(costs), dtype=float)
    if accs.size == 0:
        return 0.0

    fairness = 1.0 - (accs.std() / (accs.mean() + 1e-8))
    fairness = float(np.clip(fairness, 0.0, 1.0))

    cost_norm = float(np.clip(1.0 - cs.mean(), 0.0, 1.0))

    js = JScore(weights or JScoreWeights())
    return js.per_client(float(accs.mean()), fairness, cost_norm)
