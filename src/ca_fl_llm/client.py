"""Flower client for federated LLM fine-tuning.

This module is a draft. The ``LLMFlowerClient`` class implements the
``flwr.client.NumPyClient`` interface; the actual training loop is stubbed
and to be filled in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .context import ClientContext, ContextEncoder
from .metrics import JScore


@dataclass
class ClientRuntime:
    """Per-client runtime state held in memory between rounds."""

    context: ClientContext
    encoder: ContextEncoder
    j_score: JScore


class LLMFlowerClient:
    """Skeleton Flower client for LoRA / CA-LoRA fine-tuning.

    The real implementation will:
      1. Load the global LoRA params into the local PEFT model.
      2. Train ``local_epochs`` (or ``max_steps_per_round``) on local data.
      3. Evaluate on a held-out local split, producing accuracy/cost signals.
      4. Compute the per-client J-score and return it as a metric.
    """

    def __init__(self, runtime: ClientRuntime, **kwargs: Any):
        self.runtime = runtime

    # NumPyClient API --------------------------------------------------------
    def get_parameters(self, config):  # pragma: no cover - stub
        raise NotImplementedError

    def fit(self, parameters, config):  # pragma: no cover - stub
        raise NotImplementedError

    def evaluate(self, parameters, config):  # pragma: no cover - stub
        raise NotImplementedError

    # Custom -----------------------------------------------------------------
    def get_context_vector(self):
        return self.runtime.encoder.encode(self.runtime.context)
