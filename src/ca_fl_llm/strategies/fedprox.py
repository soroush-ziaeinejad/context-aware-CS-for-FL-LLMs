"""Thin wrapper over Flower's FedProx."""

from __future__ import annotations

from typing import Any


class FedProxStrategy:
    def __init__(self, proximal_mu: float = 0.01, **kwargs: Any):
        self.proximal_mu = proximal_mu
        self.kwargs = kwargs

    def to_flower(self):
        from flwr.server.strategy import FedProx
        return FedProx(proximal_mu=self.proximal_mu, **self.kwargs)
