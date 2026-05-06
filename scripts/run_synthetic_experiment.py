"""Synthetic federated experiment that exercises the *real* strategy code.

Goal
----
Validate that the package's selectors and strategies work end-to-end,
and quantify the benefit of the context-aware variants on a controlled,
fast, fully-reproducible task -- *before* paying the cost of LLM training.

What it does
------------
- Generates a multi-class synthetic classification task.
- Splits it across N clients with Dirichlet (alpha) non-IID label skew, plus
  heterogeneous data sizes (some clients have ~10x more data than others).
- Uses a multinomial-logistic-regression "model" so a federated round is
  just a few NumPy gradient steps -- the strategy logic is identical to
  the deep-learning case but the experiment runs in seconds.
- Runs four configurations on the *same* data + seed and compares:
      A) FedAvg     + Random selector            (pure vanilla)
      B) FedAvg     + J-score selector           (CA selection only)
      C) CA-FedAvg  + Random selector            (CA aggregation only)
      D) CA-FedAvg  + J-score selector           (fully context-aware)
- Records per-round global accuracy, macro-F1-fairness, and aggregate
  J-score; saves CSV + PNG.

Run
---
    python scripts/run_synthetic_experiment.py
    python scripts/run_synthetic_experiment.py --rounds 30 --num-clients 30 --alpha 0.1
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ca_fl_llm.metrics import JScore  # noqa: E402
from ca_fl_llm.metrics.j_score import JScoreWeights  # noqa: E402
from ca_fl_llm.selection import (  # noqa: E402
    JScoreSelector,
    PowerOfChoiceSelector,
    RandomSelector,
)
from ca_fl_llm.strategies import CAFedAvgStrategy  # noqa: E402


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def make_synthetic(
    n_samples: int,
    n_features: int,
    n_classes: int,
    seed: int,
    cluster_std: float = 3.5,   # noise; closer to / above center spread => harder
    center_std: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-class Gaussian-mixture data. Tuned so the global Bayes-optimal
    accuracy is roughly 60-75% — i.e. there is real headroom and methods
    can differentiate."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=center_std, size=(n_classes, n_features))
    y = rng.integers(0, n_classes, size=n_samples)
    X = centers[y] + rng.normal(scale=cluster_std, size=(n_samples, n_features))
    return X.astype(np.float32), y.astype(np.int64)


def dirichlet_partition(
    y: np.ndarray, num_clients: int, alpha: float, seed: int
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    parts: list[list[int]] = [[] for _ in range(num_clients)]
    for c in classes:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        prop = rng.dirichlet([alpha] * num_clients)
        cuts = (np.cumsum(prop) * len(idx)).astype(int)[:-1]
        for i, chunk in enumerate(np.split(idx, cuts)):
            parts[i].extend(chunk.tolist())
    return [np.asarray(p, dtype=int) for p in parts]


# ---------------------------------------------------------------------------
# Federated multinomial logistic regression
# ---------------------------------------------------------------------------
@dataclass
class FLConfig:
    n_features: int = 30
    n_classes: int = 10
    n_samples: int = 6_000
    num_clients: int = 20
    alpha: float = 0.1            # lower = more non-IID
    rounds: int = 25
    clients_per_round: int = 5
    local_steps: int = 3
    local_lr: float = 0.05
    seed: int = 0


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predict(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    return softmax(X @ W).argmax(axis=1)


def accuracy(W: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    if len(X) == 0:
        return 0.0
    return float((predict(W, X) == y).mean())


def per_class_recall(W: np.ndarray, X: np.ndarray, y: np.ndarray, K: int) -> np.ndarray:
    out = np.zeros(K)
    for c in range(K):
        mask = y == c
        if mask.any():
            out[c] = (predict(W, X[mask]) == c).mean()
    return out


def local_train(
    W: np.ndarray, X: np.ndarray, y: np.ndarray, steps: int, lr: float, K: int
) -> np.ndarray:
    """A few full-batch SGD steps of multinomial logistic regression."""
    W = W.copy()
    n = len(X)
    if n == 0:
        return W
    Y = np.eye(K, dtype=np.float32)[y]
    for _ in range(steps):
        P = softmax(X @ W)
        grad = X.T @ (P - Y) / n
        W -= lr * grad
    return W


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def fedavg_aggregate(
    deltas: list[np.ndarray], n_examples: list[int]
) -> np.ndarray:
    n = np.asarray(n_examples, dtype=float)
    w = n / n.sum()
    return np.tensordot(w, np.stack(deltas, axis=0), axes=1)


def ca_fedavg_aggregate(deltas: list[np.ndarray], j_scores: list[float]) -> np.ndarray:
    """Re-uses the package's CAFedAvgStrategy.aggregate_weights."""
    strat = CAFedAvgStrategy()
    # aggregate_weights expects Sequence[Sequence[np.ndarray]] (one list of
    # tensors per client). Wrap each delta as a single-element list and unwrap.
    out = strat.aggregate_weights(
        [[d] for d in deltas], j_scores=j_scores
    )
    return out[0]


# ---------------------------------------------------------------------------
# J-score components
# ---------------------------------------------------------------------------
def client_j_score(
    W: np.ndarray, X: np.ndarray, y: np.ndarray, K: int, n_max: int, evaluator: JScore
) -> tuple[float, float, float, float]:
    if len(X) == 0:
        return 0.0, 0.0, 0.0, 0.0
    acc = accuracy(W, X, y)
    rec = per_class_recall(W, X, y, K)
    fairness = float(1.0 - np.clip(rec.std() / (rec.mean() + 1e-8), 0.0, 1.0))
    cost = float(np.clip(len(X) / max(n_max, 1), 0.0, 1.0))  # bigger = costlier
    cost_norm = 1.0 - cost
    score = evaluator.per_client(acc, fairness, cost_norm)
    return score, acc, fairness, cost_norm


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_one(
    name: str,
    W0: np.ndarray,
    Xc: list[np.ndarray],
    yc: list[np.ndarray],
    Xte: np.ndarray,
    yte: np.ndarray,
    cfg: FLConfig,
    *,
    aggregator: str,        # "fedavg" | "ca_fedavg"
    selector_name: str,     # "random" | "j_score" | "poc"
    out_rows: list[dict],
):
    K = cfg.n_classes
    n_max = max(len(x) for x in Xc)
    js = JScore(JScoreWeights(accuracy=0.5, fairness=0.3, cost=0.2))
    rng = np.random.default_rng(cfg.seed)

    if selector_name == "random":
        sel = RandomSelector(seed=cfg.seed)
    elif selector_name == "poc":
        sel = PowerOfChoiceSelector(d=2 * cfg.clients_per_round, seed=cfg.seed)
    else:
        sel = JScoreSelector(mode="softmax", temperature=0.4, seed=cfg.seed)

    client_ids = [f"c{i}" for i in range(cfg.num_clients)]
    j_score_ema: dict[str, float] = {c: 0.5 for c in client_ids}  # warm prior

    W = W0.copy()
    for r in range(1, cfg.rounds + 1):
        # ---- selection ----------------------------------------------------
        if selector_name == "random":
            chosen = sel.select(client_ids, cfg.clients_per_round)
        elif selector_name == "poc":
            chosen = sel.select(client_ids, cfg.clients_per_round, j_score_ema)
        else:
            chosen = sel.select(client_ids, cfg.clients_per_round, j_score_ema)
        chosen_idx = [int(c[1:]) for c in chosen]

        # ---- local training ----------------------------------------------
        local_Ws = [local_train(W, Xc[i], yc[i], cfg.local_steps, cfg.local_lr, K)
                    for i in chosen_idx]
        deltas = local_Ws  # we aggregate the *new* weights directly
        n_ex = [len(Xc[i]) for i in chosen_idx]

        # ---- per-client J-score on local data (post-train) ---------------
        client_scores = []
        for i, Wi in zip(chosen_idx, local_Ws):
            s, _acc, _f, _c = client_j_score(Wi, Xc[i], yc[i], K, n_max, js)
            client_scores.append(s)
            j_score_ema[client_ids[i]] = 0.5 * j_score_ema[client_ids[i]] + 0.5 * s

        # ---- aggregation -------------------------------------------------
        if aggregator == "fedavg":
            W = fedavg_aggregate(deltas, n_ex)
        else:  # ca_fedavg
            W = ca_fedavg_aggregate(deltas, client_scores)

        # ---- global eval -------------------------------------------------
        g_acc = accuracy(W, Xte, yte)
        rec = per_class_recall(W, Xte, yte, K)
        g_fair = float(1.0 - np.clip(rec.std() / (rec.mean() + 1e-8), 0.0, 1.0))
        g_cost = float(np.mean([len(Xc[i]) / n_max for i in chosen_idx]))
        g_j = js.per_client(g_acc, g_fair, 1.0 - g_cost)

        out_rows.append({
            "method": name,
            "aggregator": aggregator,
            "selector": selector_name,
            "round": r,
            "test_accuracy": round(g_acc, 6),
            "fairness": round(g_fair, 6),
            "j_score": round(g_j, 6),
            "selected": ";".join(chosen),
        })


def _run_seed(seed: int, args, methods) -> list[dict]:
    cfg = FLConfig(
        rounds=args.rounds,
        num_clients=args.num_clients,
        clients_per_round=args.clients_per_round,
        alpha=args.alpha,
        seed=seed,
    )
    X, y = make_synthetic(cfg.n_samples, cfg.n_features, cfg.n_classes, cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(len(X))
    n_te = int(0.2 * len(X))
    te_idx, tr_idx = perm[:n_te], perm[n_te:]
    Xte, yte = X[te_idx], y[te_idx]
    Xtr, ytr = X[tr_idx], y[tr_idx]

    parts = dirichlet_partition(ytr, cfg.num_clients, cfg.alpha, cfg.seed)
    sizes_rng = np.random.default_rng(cfg.seed + 1)
    Xc, yc = [], []
    for p in parts:
        keep = max(20, int(len(p) * sizes_rng.uniform(0.1, 1.0)))
        p = p[:keep]
        Xc.append(Xtr[p])
        yc.append(ytr[p])

    W0 = np.zeros((cfg.n_features, cfg.n_classes), dtype=np.float32)

    rows: list[dict] = []
    for name, agg, selector in methods:
        run_one(name, W0, Xc, yc, Xte, yte, cfg,
                aggregator=agg, selector_name=selector, out_rows=rows)
    for r in rows:
        r["seed"] = seed
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--num-clients", type=int, default=20)
    ap.add_argument("--clients-per-round", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.1, help="Dirichlet alpha (lower = more non-IID)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                    help="Seeds to average over")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "synthetic")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    methods = [
        ("FedAvg + Random",        "fedavg",     "random"),
        ("FedAvg + J-score",       "fedavg",     "j_score"),
        ("CA-FedAvg + Random",     "ca_fedavg",  "random"),
        ("CA-FedAvg + J-score",    "ca_fedavg",  "j_score"),
    ]

    all_rows: list[dict] = []
    for s in args.seeds:
        all_rows.extend(_run_seed(s, args, methods))
        print(f"  - seed {s} done")

    # write per-seed CSV
    csv_path = args.out_dir / "results.csv"
    keys = list(all_rows[0].keys())
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    print(f"[ca-fl-llm] wrote {csv_path}  ({len(all_rows)} rows over {len(args.seeds)} seeds)")

    # ---- mean ± std summary ---------------------------------------------
    print("\nFinal-round mean ± std across seeds:")
    print(f"{'Method':<26} {'Acc (mean±std)':>20} {'Fair':>20} {'J':>20}")
    summary: dict[str, dict[str, list[float]]] = {}
    for name, _, _ in methods:
        accs, fairs, js_ = [], [], []
        for s in args.seeds:
            last = [r for r in all_rows
                    if r["method"] == name and r["seed"] == s
                    and r["round"] == args.rounds][0]
            accs.append(last["test_accuracy"])
            fairs.append(last["fairness"])
            js_.append(last["j_score"])
        summary[name] = {"acc": accs, "fair": fairs, "j": js_}
        print(f"{name:<26} {np.mean(accs):>10.4f}±{np.std(accs):.3f} "
              f"{np.mean(fairs):>10.4f}±{np.std(fairs):.3f} "
              f"{np.mean(js_):>10.4f}±{np.std(js_):.3f}")

    # write aggregated summary
    sum_path = args.out_dir / "summary.csv"
    with sum_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "metric", "mean", "std"])
        for name, d in summary.items():
            for k in ("acc", "fair", "j"):
                w.writerow([name, k, np.mean(d[k]), np.std(d[k])])
    print(f"[ca-fl-llm] wrote {sum_path}")

    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            metrics = ("test_accuracy", "fairness", "j_score")
            titles = ("Test Accuracy", "Fairness", "J-score")
            for name, _, _ in methods:
                # mean ± std curve across seeds
                rounds = sorted({r["round"] for r in all_rows if r["method"] == name})
                for ax, m in zip(axes, metrics):
                    means, stds = [], []
                    for rnd in rounds:
                        vals = [r[m] for r in all_rows
                                if r["method"] == name and r["round"] == rnd]
                        means.append(np.mean(vals)); stds.append(np.std(vals))
                    means = np.asarray(means); stds = np.asarray(stds)
                    ax.plot(rounds, means, label=name)
                    ax.fill_between(rounds, means - stds, means + stds, alpha=0.15)
            for ax, t in zip(axes, titles):
                ax.set_title(t); ax.set_xlabel("round"); ax.grid(alpha=0.3)
            axes[0].legend(loc="lower right", fontsize=8)
            plt.suptitle(f"Synthetic FL  |  N={args.num_clients}  α={args.alpha}  "
                         f"seeds={len(args.seeds)}", y=1.02, fontsize=10)
            plt.tight_layout()
            png_path = args.out_dir / "results.png"
            plt.savefig(png_path, dpi=130, bbox_inches="tight")
            print(f"[ca-fl-llm] wrote {png_path}")
        except ImportError:
            print("[ca-fl-llm] matplotlib not installed — skipping plot")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
