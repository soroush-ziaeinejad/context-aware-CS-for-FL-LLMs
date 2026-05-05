"""Thin wrapper over Flower's FedAvg.

Kept here so the strategy import surface in ``ca_fl_llm.strategies`` is
uniform across vanilla and context-aware variants.
"""

from __future__ import annotations

from typing import Any


class FedAvgStrategy:
    def __init__(self, **kwargs: Any):
        self.kwargs = kwargs

    def to_flower(self):
        from flwr.server.strategy import FedAvg
        return FedAvg(**self.kwargs)
