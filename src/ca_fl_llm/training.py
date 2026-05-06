"""Local LoRA training and evaluation for the Flower client.

Kept deliberately small so the federated round logic stays readable.
Heavy deps (torch / transformers / peft / datasets) are imported lazily
inside the functions so the rest of the package can still be imported in
environments where those are not installed (e.g. the unit-test runner).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


# ---------------------------------------------------------------------------
# Tokenization / batching
# ---------------------------------------------------------------------------
def format_instruction_example(ex: dict) -> str:
    """Format a Dolly/Alpaca-style example as a single training string."""
    instr = ex.get("instruction", "")
    ctx = ex.get("context", "") or ex.get("input", "") or ""
    resp = ex.get("response", "") or ex.get("output", "") or ""
    if ctx:
        return f"### Instruction:\n{instr}\n\n### Context:\n{ctx}\n\n### Response:\n{resp}"
    return f"### Instruction:\n{instr}\n\n### Response:\n{resp}"


def tokenize_dataset(examples: Iterable[dict], tokenizer, max_seq_len: int):
    """Tokenize an iterable of dict examples; returns list of input_ids tensors."""
    import torch

    out = []
    for ex in examples:
        text = format_instruction_example(ex)
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_seq_len,
            return_tensors="pt",
            padding=False,
        )
        out.append(enc["input_ids"][0])
    return out


def collate_for_clm(batch, pad_token_id: int, device: str = "cpu"):
    import torch

    max_len = max(b.shape[0] for b in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    attn = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        input_ids[i, : b.shape[0]] = b
        attn[i, : b.shape[0]] = 1
    labels = input_ids.clone()
    labels[attn == 0] = -100
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attn.to(device),
        "labels": labels.to(device),
    }


# ---------------------------------------------------------------------------
# LoRA parameter shuttling
# ---------------------------------------------------------------------------
def get_lora_state_dict(model) -> dict:
    """Return ONLY the LoRA adapter tensors as a {name: cpu_tensor} dict."""
    sd = {}
    for name, p in model.named_parameters():
        if "lora_" in name:
            sd[name] = p.detach().cpu()
    return sd


def lora_params_as_arrays(model) -> list[np.ndarray]:
    sd = get_lora_state_dict(model)
    return [t.numpy() for _, t in sorted(sd.items())]


def set_lora_params(model, arrays: list[np.ndarray]):
    import torch

    sd = get_lora_state_dict(model)
    if len(arrays) != len(sd):
        raise ValueError(
            f"LoRA tensor count mismatch: model has {len(sd)} but got {len(arrays)}"
        )
    for (name, _), arr in zip(sorted(sd.items()), arrays):
        # locate the actual parameter and copy in
        param = dict(model.named_parameters())[name]
        with torch.no_grad():
            param.copy_(torch.from_numpy(np.asarray(arr)).to(param.device))


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------
@dataclass
class LocalTrainConfig:
    learning_rate: float = 2.0e-4
    per_device_batch_size: int = 4
    grad_accum_steps: int = 1
    max_steps: int = 50
    max_seq_len: int = 384
    device: str = "cpu"


def train_local(
    model,
    tokenizer,
    train_examples: list[dict],
    cfg: LocalTrainConfig,
) -> dict[str, float]:
    """Run up to ``cfg.max_steps`` SGD steps on local data; returns metrics."""
    import torch
    from torch.optim import AdamW

    model.to(cfg.device)
    model.train()
    opt = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
    )

    tokenized = tokenize_dataset(train_examples, tokenizer, cfg.max_seq_len)
    if not tokenized:
        return {"train_loss": float("nan"), "steps": 0}

    pad = tokenizer.pad_token_id
    losses, steps = [], 0
    rng = np.random.default_rng(0)
    while steps < cfg.max_steps:
        idx = rng.choice(len(tokenized), size=min(cfg.per_device_batch_size, len(tokenized)),
                         replace=False)
        batch = collate_for_clm([tokenized[i] for i in idx], pad, device=cfg.device)
        out = model(**batch)
        loss = out.loss / cfg.grad_accum_steps
        loss.backward()
        if (steps + 1) % cfg.grad_accum_steps == 0:
            opt.step()
            opt.zero_grad()
        losses.append(float(out.loss.detach().cpu()))
        steps += 1

    return {
        "train_loss": float(np.mean(losses)) if losses else float("nan"),
        "steps": steps,
    }


def evaluate_local(
    model,
    tokenizer,
    eval_examples: list[dict],
    *,
    max_seq_len: int = 384,
    device: str = "cpu",
    max_examples: int = 32,
) -> dict[str, float]:
    """Compute mean cross-entropy + token-level accuracy on a held-out split."""
    import torch

    if not eval_examples:
        return {"eval_loss": float("nan"), "accuracy": 0.0}

    eval_examples = eval_examples[:max_examples]
    tokenized = tokenize_dataset(eval_examples, tokenizer, max_seq_len)
    pad = tokenizer.pad_token_id
    model.to(device).eval()

    total_loss, total_correct, total_tokens = 0.0, 0, 0
    with torch.no_grad():
        for tok in tokenized:
            batch = collate_for_clm([tok], pad, device=device)
            out = model(**batch)
            logits = out.logits[:, :-1, :]
            tgt = batch["labels"][:, 1:]
            mask = tgt != -100
            preds = logits.argmax(-1)
            total_correct += int(((preds == tgt) & mask).sum().item())
            total_tokens += int(mask.sum().item())
            total_loss += float(out.loss.item())
    n = max(len(tokenized), 1)
    return {
        "eval_loss": total_loss / n,
        "accuracy": (total_correct / total_tokens) if total_tokens else 0.0,
    }
