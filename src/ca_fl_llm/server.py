"""Flower server orchestration.

Implements:
  - ``run_simulation``: thin wrapper over flwr.simulation.start_simulation
    that records per-round metrics into a list-of-dicts log.
  - ``CAFedAvgFlower``: a Flower-native Strategy subclass that reuses the
    pure-NumPy aggregation in ``ca_fl_llm.strategies.CAFedAvgStrategy`` so
    aggregation is *J-score-weighted* instead of ``num_examples``-weighted.

Heavy imports are lazy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from .strategies import CAFedAvgStrategy as PureCAFedAvg


@dataclass
class ServerConfig:
    num_clients: int = 10
    rounds: int = 10
    clients_per_round: int = 5
    strategy: str = "fedavg"        # fedavg | ca_fedavg
    selection: str = "random"       # random | j_score | poc
    fraction_fit: float = 1.0
    fraction_eval: float = 0.0
    log: list[dict[str, float]] = field(default_factory=list)


def _agg_train_metrics(metrics_list):
    """Flower fit_metrics_aggregation_fn — average the floats we get back."""
    if not metrics_list:
        return {}
    n_total = sum(n for n, _ in metrics_list)
    out: dict[str, float] = {}
    keys = {k for _, m in metrics_list for k in m if isinstance(m[k], (int, float))}
    for k in keys:
        s = 0.0
        for n, m in metrics_list:
            v = m.get(k)
            if isinstance(v, (int, float)):
                s += float(v) * n
        out[k] = s / max(n_total, 1)
    return out


def build_ca_fedavg(j_score_temperature: float = 1.0, **fedavg_kwargs):
    """Return a Flower Strategy that aggregates LoRA tensors by J-score weight.

    Falls back to ``num_examples`` weighting in any round where the clients
    don't report a numeric ``j_score`` metric (e.g. round 1).
    """
    from flwr.common import (FitRes, NDArrays, Parameters, Status, ndarrays_to_parameters,
                             parameters_to_ndarrays)
    from flwr.server.client_proxy import ClientProxy
    from flwr.server.strategy import FedAvg

    pure = PureCAFedAvg(j_score_temperature=j_score_temperature)

    class CAFedAvgFlower(FedAvg):
        def aggregate_fit(self, server_round, results, failures):
            if not results:
                return None, {}
            client_arrays: list[list[np.ndarray]] = []
            j_scores: list[float] = []
            for _proxy, fitres in results:
                arrs = parameters_to_ndarrays(fitres.parameters)
                client_arrays.append(arrs)
                j = fitres.metrics.get("j_score") if fitres.metrics else None
                j_scores.append(float(j) if isinstance(j, (int, float)) else 1.0)
            agg = pure.aggregate_weights(client_arrays, j_scores)
            params = ndarrays_to_parameters(agg)
            metrics = self.fit_metrics_aggregation_fn(
                [(fr.num_examples, fr.metrics) for _, fr in results]
            ) if self.fit_metrics_aggregation_fn else {}
            metrics["agg_j_temperature"] = float(j_score_temperature)
            metrics["mean_client_j"] = float(np.mean(j_scores))
            return params, metrics

    return CAFedAvgFlower(
        fit_metrics_aggregation_fn=_agg_train_metrics,
        evaluate_metrics_aggregation_fn=_agg_train_metrics,
        **fedavg_kwargs,
    )


def build_fedavg(**fedavg_kwargs):
    from flwr.server.strategy import FedAvg
    return FedAvg(
        fit_metrics_aggregation_fn=_agg_train_metrics,
        evaluate_metrics_aggregation_fn=_agg_train_metrics,
        **fedavg_kwargs,
    )


def run_simulation(
    *,
    client_fn: Callable,
    cfg: ServerConfig,
    initial_parameters=None,
    client_resources: Optional[dict] = None,
    on_fit_config_fn: Optional[Callable[[int], dict]] = None,
):
    """Run a Flower simulation and return a list of per-round metric dicts."""
    import flwr as fl

    common = dict(
        fraction_fit=cfg.fraction_fit,
        fraction_evaluate=cfg.fraction_eval,
        min_fit_clients=cfg.clients_per_round,
        min_evaluate_clients=max(1, cfg.clients_per_round // 2),
        min_available_clients=cfg.num_clients,
        on_fit_config_fn=on_fit_config_fn,
    )
    if initial_parameters is not None:
        common["initial_parameters"] = initial_parameters

    if cfg.strategy == "ca_fedavg":
        strategy = build_ca_fedavg(**common)
    else:
        strategy = build_fedavg(**common)

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=cfg.num_clients,
        config=fl.server.ServerConfig(num_rounds=cfg.rounds),
        strategy=strategy,
        client_resources=client_resources or {"num_cpus": 1},
    )

    log: list[dict[str, float]] = []
    for r in range(1, cfg.rounds + 1):
        row: dict[str, float] = {"round": r, "strategy": cfg.strategy, "selection": cfg.selection}
        # train loss
        try:
            row["distributed_train_loss"] = float(
                dict(history.losses_distributed).get(r, float("nan"))
            )
        except Exception:
            pass
        for k, v in (history.metrics_distributed_fit or {}).items():
            d = dict(v)
            if r in d:
                row[f"fit/{k}"] = float(d[r])
        for k, v in (history.metrics_distributed or {}).items():
            d = dict(v)
            if r in d:
                row[f"eval/{k}"] = float(d[r])
        log.append(row)
    cfg.log = log
    return log
