"""Federated server orchestration (Flower).

The server is responsible for:
  - building the strategy (FedAvg / FedProx / CA-FedAvg / ...)
  - building the selector (random / power-of-choice / J-score)
  - running ``flwr.simulation.start_simulation`` with N virtual clients
  - logging J-score and standard FL metrics per round.

This is a draft. The function below returns a config dict the runner can
introspect; wiring the actual Flower simulation is a follow-up step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ServerConfig:
    num_clients: int = 10
    rounds: int = 10
    clients_per_round: int = 5
    strategy: str = "fedavg"
    selection: str = "random"


def build_server(cfg: ServerConfig) -> dict[str, Any]:
    """Construct strategy + selector and return a description dict.

    The dict is consumed by ``scripts/run_experiment.py`` to either run the
    real Flower simulation (when the LoRA training loop is filled in) or
    print the planned experiment in dry-run mode.
    """
    from .selection import build_selector
    from .strategies import build_strategy

    strategy = build_strategy(cfg.strategy)
    selector = build_selector(cfg.selection)

    return {
        "strategy": strategy,
        "selector": selector,
        "num_clients": cfg.num_clients,
        "rounds": cfg.rounds,
        "clients_per_round": cfg.clients_per_round,
    }
