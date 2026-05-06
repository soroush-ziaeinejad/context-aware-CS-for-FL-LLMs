"""Run a real federated LoRA fine-tuning experiment with Flower.

Defaults are set to be runnable on a single CPU laptop in ~5-15 minutes:
  * tiny base model (sshleifer/tiny-gpt2 by default; pythia-160m for "real")
  * 4 virtual clients
  * 3 rounds, ~30 local steps each

Larger configs (more clients, real models, more rounds) can be set via flags.

Usage:
  python scripts/run_llm_experiment.py                    # smoke run
  python scripts/run_llm_experiment.py \
      --model EleutherAI/pythia-160m --num-clients 6 --rounds 5 \
      --strategy ca_fedavg --adapter ca_lora --dataset dolly
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ca_fl_llm.client import make_client_fn  # noqa: E402
from ca_fl_llm.context import ClientContext  # noqa: E402
from ca_fl_llm.models import (  # noqa: E402
    CALoRAConfig, LoRAConfig, build_ca_lora_model, build_lora_model,
)
from ca_fl_llm.server import ServerConfig, run_simulation  # noqa: E402
from ca_fl_llm.training import LocalTrainConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Tiny built-in instruction dataset (used when --dataset toy is selected)
# ---------------------------------------------------------------------------
_TOY_EXAMPLES = [
    {"instruction": "What is the capital of France?",  "response": "Paris."},
    {"instruction": "What is 2 + 2?",                  "response": "4."},
    {"instruction": "Translate 'hello' to Spanish.",   "response": "hola."},
    {"instruction": "Name a primary color.",           "response": "red."},
    {"instruction": "Square root of 81.",              "response": "9."},
    {"instruction": "Capital of Japan?",               "response": "Tokyo."},
    {"instruction": "Who wrote Hamlet?",               "response": "William Shakespeare."},
    {"instruction": "Largest planet?",                 "response": "Jupiter."},
    {"instruction": "Boiling point of water (C).",     "response": "100."},
    {"instruction": "Opposite of hot.",                "response": "cold."},
    {"instruction": "Continent of Egypt.",             "response": "Africa."},
    {"instruction": "First letter of the alphabet.",   "response": "A."},
] * 8  # ~96 examples; enough for a smoke run


def load_dataset(name: str, max_examples: int) -> list[dict]:
    name = name.lower()
    if name == "toy":
        return _TOY_EXAMPLES[:max_examples]
    if name == "dolly":
        from datasets import load_dataset as hf_load
        ds = hf_load("databricks/databricks-dolly-15k", split="train")
        ds = ds.shuffle(seed=0).select(range(min(max_examples, len(ds))))
        return [dict(ex) for ex in ds]
    if name == "alpaca":
        from datasets import load_dataset as hf_load
        ds = hf_load("tatsu-lab/alpaca", split="train")
        ds = ds.shuffle(seed=0).select(range(min(max_examples, len(ds))))
        return [dict(ex) for ex in ds]
    raise ValueError(f"Unknown dataset: {name}")


def partition_examples(examples: list[dict], num_clients: int, seed: int = 0):
    """Heterogeneous split: clients get different sizes (Zipf-ish)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(examples))
    rng.shuffle(idx)
    weights = 1.0 / (1.0 + np.arange(num_clients))
    weights = weights / weights.sum()
    cuts = (np.cumsum(weights) * len(idx)).astype(int)[:-1]
    parts = np.split(idx, cuts)
    out = {}
    for i, p in enumerate(parts):
        cid = f"c{i}"
        if len(p) < 4:
            extra = rng.choice(idx, size=4 - len(p), replace=True)
            p = np.concatenate([p, extra])
        # 80/20 train/eval
        split = max(2, int(0.8 * len(p)))
        train = [examples[j] for j in p[:split]]
        eval_ = [examples[j] for j in p[split:]] or [examples[p[0]]]
        out[cid] = {"train": train, "eval": eval_}
    return out


def make_context(cid: str, train: list[dict], rng: np.random.Generator) -> ClientContext:
    n = len(train)
    # crude label_entropy proxy: instruction length variance
    if n:
        lens = [len(ex.get("instruction", "")) for ex in train]
        ent = math.log(1 + np.std(lens) + 1e-6)
    else:
        ent = 0.0
    return ClientContext(
        client_id=cid,
        num_examples=n,
        label_entropy=float(ent),
        domain_id=int(cid[1:]) % 4,
        seq_len_mean=float(np.mean([len(ex.get("instruction", "")) for ex in train]) if n else 0.0),
        compute_score=float(rng.uniform(0.4, 1.0)),
        bandwidth_score=float(rng.uniform(0.4, 1.0)),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sshleifer/tiny-gpt2",
                    help="HF model id. Use EleutherAI/pythia-160m for a real run.")
    ap.add_argument("--dataset", default="toy", choices=["toy", "dolly", "alpaca"])
    ap.add_argument("--max-examples", type=int, default=96)
    ap.add_argument("--num-clients", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--clients-per-round", type=int, default=2)
    ap.add_argument("--strategy", default="fedavg", choices=["fedavg", "ca_fedavg"])
    ap.add_argument("--adapter", default="lora", choices=["lora", "ca_lora"])
    ap.add_argument("--lora-r", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-len", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-modules", nargs="+",
                    default=["c_attn"],
                    help="LoRA target modules; use ['query_key_value'] for pythia, "
                         "['c_attn'] for gpt2-family.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "llm")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ca-fl-llm] dataset={args.dataset} model={args.model}")
    examples = load_dataset(args.dataset, args.max_examples)
    print(f"[ca-fl-llm] loaded {len(examples)} examples; partitioning across "
          f"{args.num_clients} clients...")
    parts = partition_examples(examples, args.num_clients, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    for cid, bundle in parts.items():
        bundle["context"] = make_context(cid, bundle["train"], rng)
        print(f"  - {cid}: train={len(bundle['train'])} eval={len(bundle['eval'])}")

    if args.adapter == "lora":
        lora_cfg = LoRAConfig(r=args.lora_r, alpha=args.lora_r * 2,
                              target_modules=args.target_modules)

        def model_factory(_ctx):
            m, t = build_lora_model(args.model, lora_cfg)
            return m, t
    else:
        ca_cfg = CALoRAConfig(base_r=args.lora_r, min_r=2, max_r=max(args.lora_r * 2, 8),
                              target_modules=args.target_modules)

        def model_factory(ctx):
            m, t, _meta = build_ca_lora_model(args.model, ca_cfg, ctx)
            return m, t

    train_cfg = LocalTrainConfig(
        learning_rate=args.lr,
        per_device_batch_size=2,
        max_steps=args.max_steps,
        max_seq_len=args.max_seq_len,
        device=args.device,
    )
    client_fn = make_client_fn(model_factory, parts, train_cfg)

    server_cfg = ServerConfig(
        num_clients=args.num_clients,
        rounds=args.rounds,
        clients_per_round=args.clients_per_round,
        strategy=args.strategy,
        selection="random",
        fraction_fit=args.clients_per_round / args.num_clients,
        fraction_eval=args.clients_per_round / args.num_clients,
    )

    print(f"[ca-fl-llm] starting Flower simulation: strategy={args.strategy}, "
          f"adapter={args.adapter}, rounds={args.rounds}")
    log = run_simulation(client_fn=client_fn, cfg=server_cfg)

    csv_path = args.out_dir / f"{args.strategy}_{args.adapter}.csv"
    keys = sorted({k for r in log for k in r.keys()})
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in log:
            w.writerow(r)
    print(f"[ca-fl-llm] wrote {csv_path}")
    print("\nPer-round log:")
    for r in log:
        print(f"  round {r.get('round'):>2}  "
              + "  ".join(f"{k}={r[k]}" for k in r if k != "round"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
