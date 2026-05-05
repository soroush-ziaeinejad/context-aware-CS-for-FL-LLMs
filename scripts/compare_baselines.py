"""Run the full vanilla-vs-context-aware baseline matrix and emit a CSV.

Usage:
    python scripts/compare_baselines.py --config configs/benchmarks.yaml [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import sys
from itertools import product
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/baselines.csv"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    common = cfg["common"]
    pairs = cfg["pairs"]

    rows = []
    for pair, ds, seed in product(pairs, common["datasets"], common["seeds"]):
        for variant in ("vanilla", "ca"):
            rows.append({
                "pair": pair["id"],
                "variant": variant,
                "dataset": ds,
                "seed": seed,
                "rounds": common["rounds"],
                "num_clients": common["num_clients"],
                "model": common["model"],
                **pair[variant],
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        keys = sorted({k for r in rows for k in r.keys()})
        with args.out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"[ca-fl-llm] Planned {len(rows)} runs -> {args.out}")

    if args.dry_run:
        print("[dry-run] Not launching simulations.")
        return 0

    print("[ca-fl-llm] NOTE: per-row Flower simulation is stubbed in this draft.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
