"""Vanilla LoRA adapter construction (baseline)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class LoRAConfig:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: Sequence[str] = field(default_factory=lambda: ("q_proj", "v_proj"))


def build_lora_model(model_name_or_path: str, cfg: LoRAConfig):
    """Returns a (model, tokenizer) tuple with a LoRA adapter attached.

    Imports are lazy so the rest of the package can be imported without
    pulling in torch / transformers / peft (useful for unit tests).
    """
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path)

    peft_cfg = LoraConfig(
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, peft_cfg)
    return model, tok
