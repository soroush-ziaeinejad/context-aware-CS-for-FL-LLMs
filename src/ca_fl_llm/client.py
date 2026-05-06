"""Flower client for federated LoRA / CA-LoRA fine-tuning of an LLM.

Lazy-imports flwr/torch/transformers/peft so the rest of the package and
the unit tests can be imported without those heavy deps installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .context import ClientContext, ContextEncoder
from .metrics import JScore
from .metrics.j_score import JScoreWeights
from .training import (
    LocalTrainConfig,
    evaluate_local,
    lora_params_as_arrays,
    set_lora_params,
    train_local,
)


@dataclass
class ClientRuntime:
    cid: str
    context: ClientContext
    encoder: ContextEncoder = field(default_factory=ContextEncoder)
    j_score: JScore = field(default_factory=JScore)
    j_ema: float = 0.5
    rounds_seen: int = 0


def _build_flwr_client(model_factory: Callable[[ClientContext], tuple],
                       train_examples: list[dict],
                       eval_examples: list[dict],
                       runtime: ClientRuntime,
                       train_cfg: LocalTrainConfig):
    """Returns a fresh Flower NumPyClient.

    ``model_factory`` returns a (model, tokenizer) pair. It is called once
    per client process so each virtual client owns its own model weights.
    """
    from flwr.client import NumPyClient

    model, tokenizer = model_factory(runtime.context)

    class _Client(NumPyClient):
        def __init__(self):
            self.model = model
            self.tokenizer = tokenizer
            self.train_examples = train_examples
            self.eval_examples = eval_examples
            self.runtime = runtime
            self.train_cfg = train_cfg

        def get_parameters(self, config):
            return lora_params_as_arrays(self.model)

        def fit(self, parameters, config):
            set_lora_params(self.model, parameters)
            train_metrics = train_local(
                self.model, self.tokenizer, self.train_examples, self.train_cfg
            )
            eval_metrics = evaluate_local(
                self.model, self.tokenizer, self.eval_examples,
                max_seq_len=self.train_cfg.max_seq_len, device=self.train_cfg.device,
            )
            # per-client J-score on local eval split
            acc = float(eval_metrics["accuracy"])
            fairness = 1.0  # no per-class stats for free-form CLM eval
            cost = 1.0 / max(self.runtime.context.compute_score, 1e-3)
            cost_norm = float(np.clip(1.0 - cost / 10.0, 0.0, 1.0))
            j = self.runtime.j_score.per_client(acc, fairness, cost_norm)
            self.runtime.j_ema = 0.5 * self.runtime.j_ema + 0.5 * j
            self.runtime.rounds_seen += 1

            new_params = lora_params_as_arrays(self.model)
            metrics = {
                "train_loss": float(train_metrics["train_loss"]),
                "eval_loss": float(eval_metrics["eval_loss"]),
                "accuracy": acc,
                "j_score": float(j),
                "j_score_ema": float(self.runtime.j_ema),
                "cid": self.runtime.cid,
            }
            return new_params, len(self.train_examples), metrics

        def evaluate(self, parameters, config):
            set_lora_params(self.model, parameters)
            m = evaluate_local(
                self.model, self.tokenizer, self.eval_examples,
                max_seq_len=self.train_cfg.max_seq_len, device=self.train_cfg.device,
            )
            return float(m["eval_loss"]), len(self.eval_examples), {
                "accuracy": float(m["accuracy"]),
            }

    return _Client().to_client()


# Public convenience wrapper used by the runner script
def make_client_fn(
    model_factory: Callable[[ClientContext], tuple],
    client_data: dict[str, dict],          # {cid: {"train": [...], "eval": [...], "context": ClientContext}}
    train_cfg: LocalTrainConfig,
):
    def client_fn(cid_or_context):
        # Flower 1.13+ may pass a Context object; older API passes cid.
        cid = getattr(cid_or_context, "node_id", cid_or_context)
        cid = str(cid)
        if cid not in client_data:
            cid = list(client_data.keys())[int(cid) % len(client_data)]
        bundle = client_data[cid]
        runtime = ClientRuntime(cid=cid, context=bundle["context"])
        return _build_flwr_client(
            model_factory=model_factory,
            train_examples=bundle["train"],
            eval_examples=bundle["eval"],
            runtime=runtime,
            train_cfg=train_cfg,
        )
    return client_fn
