"""Context-Aware LoRA (CA-LoRA).

Difference from vanilla LoRA: the per-client LoRA hyperparameters
(rank, alpha, dropout) and the *scaling* applied to the adapter delta are
modulated by the client's context vector. Clients with richer / cleaner
data get a higher rank; clients on tight compute budgets get a lower rank
and an aggressive learning-rate scaling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..context import ClientContext


@dataclass
class CALoRAConfig:
    base_r: int = 8
    min_r: int = 2
    max_r: int = 32
    alpha_ratio: float = 2.0       # alpha = alpha_ratio * r
    dropout: float = 0.05
    target_modules: Sequence[str] = field(default_factory=lambda: ("q_proj", "v_proj"))


def rank_for_context(ctx: ClientContext, cfg: CALoRAConfig) -> int:
    """Map a client context to a LoRA rank.

    Heuristic (tunable): rank scales with data volume and label entropy,
    and is shrunk for slow / bandwidth-limited clients.
    """
    data_signal = np.log1p(max(ctx.num_examples, 0)) / np.log1p(10_000)
    diversity = float(np.clip(ctx.label_entropy / 4.0, 0.0, 1.0))
    sys_signal = float(np.clip(0.5 * ctx.compute_score + 0.5 * ctx.bandwidth_score, 0.0, 1.0))
    score = 0.5 * data_signal + 0.3 * diversity + 0.2 * sys_signal
    r = int(round(cfg.min_r + score * (cfg.max_r - cfg.min_r)))
    return max(cfg.min_r, min(cfg.max_r, r))


def build_ca_lora_model(model_name_or_path: str, cfg: CALoRAConfig, ctx: ClientContext):
    """Per-client adapter whose rank/alpha depend on the client context."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    r = rank_for_context(ctx, cfg)
    alpha = max(1, int(round(cfg.alpha_ratio * r)))

    tok = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path)

    peft_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=cfg.dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, peft_cfg)
    return model, tok, {"r": r, "alpha": alpha}
