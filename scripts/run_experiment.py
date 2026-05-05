"""Run a single FL experiment from a YAML config.

Usage:
    python scripts/run_experiment.py --config configs/default.yaml [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ca_fl_llm.metrics import JScore  # noqa: E402
from ca_fl_llm.metrics.j_score import JScoreWeights  # noqa: E402
from ca_fl_llm.server import ServerConfig, build_server  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the plan without running the simulation.")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    fed = cfg["federated"]
    server_cfg = ServerConfig(
        num_clients=fed["num_clients"],
        rounds=fed["rounds"],
        clients_per_round=fed["clients_per_round"],
        strategy=fed["strategy"],
        selection=fed["selection"],
    )
    plan = build_server(server_cfg)

    js_cfg = cfg.get("j_score", {})
    js = JScore(JScoreWeights(**js_cfg.get("weights", {})))

    print(f"[ca-fl-llm] Loaded config: {args.config}")
    print(f"  strategy        = {server_cfg.strategy}")
    print(f"  selection       = {server_cfg.selection}")
    print(f"  num_clients     = {server_cfg.num_clients}")
    print(f"  rounds          = {server_cfg.rounds}")
    print(f"  clients/round   = {server_cfg.clients_per_round}")
    print(f"  J-score weights = {js.weights}")

    if args.dry_run:
        print("[dry-run] Skipping Flower simulation.")
        return 0

    print("[ca-fl-llm] NOTE: Flower simulation loop is stubbed in this draft.")
    print("           See ca_fl_llm.client.LLMFlowerClient and ca_fl_llm.server.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
