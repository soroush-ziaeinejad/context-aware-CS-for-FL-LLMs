"""Smoke tests that don't require torch/transformers."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_import_package():
    import ca_fl_llm
    assert ca_fl_llm.__version__


def test_j_score_basic():
    from ca_fl_llm.metrics import JScore, j_score

    js = JScore()
    s = js.per_client(accuracy=0.8, fairness=0.9, cost=0.7)
    assert 0.0 <= s <= 1.0

    s2 = j_score(accuracies=[0.7, 0.8, 0.9], costs=[0.1, 0.2, 0.3])
    assert 0.0 <= s2 <= 1.0


def test_selectors():
    from ca_fl_llm.selection import (
        JScoreSelector,
        PowerOfChoiceSelector,
        RandomSelector,
    )

    ids = [f"c{i}" for i in range(10)]
    assert len(RandomSelector(seed=0).select(ids, 3)) == 3
    assert len(PowerOfChoiceSelector(d=6, seed=0).select(ids, 3, {i: 0.0 for i in ids})) == 3
    assert len(JScoreSelector(seed=0).select(ids, 3, {i: 0.5 for i in ids})) == 3


def test_partition_iid():
    from ca_fl_llm.data import PartitionConfig, partition_dataset

    class FakeDS:
        def __init__(self, n): self.n = n
        def __len__(self): return self.n

    parts = partition_dataset(FakeDS(100), PartitionConfig(scheme="iid", num_clients=4))
    assert len(parts) == 4
    assert sum(len(p) for p in parts) == 100


def test_ca_fedavg_aggregation_matches_when_uniform():
    import numpy as np
    from ca_fl_llm.strategies import CAFedAvgStrategy

    rng = np.random.default_rng(0)
    layers = [rng.normal(size=(3, 3)).astype(np.float32) for _ in range(2)]
    clients = [layers, [l + 0.1 for l in layers], [l - 0.1 for l in layers]]
    strat = CAFedAvgStrategy()
    agg = strat.aggregate_weights(clients, j_scores=[1.0, 1.0, 1.0])
    expected = [np.mean([c[i] for c in clients], axis=0) for i in range(2)]
    for a, e in zip(agg, expected):
        assert np.allclose(a, e, atol=1e-6)


def test_llm_modules_import_without_heavy_deps():
    """training.py / client.py / server.py must import without
    torch/flwr/transformers being installed (heavy deps are lazy)."""
    import ca_fl_llm.training as T
    import ca_fl_llm.client as C
    import ca_fl_llm.server as S

    cfg = T.LocalTrainConfig(max_steps=1)
    assert cfg.learning_rate > 0
    assert C.ClientRuntime
    assert S.ServerConfig().rounds > 0


def test_format_instruction_example():
    from ca_fl_llm.training import format_instruction_example
    s = format_instruction_example({"instruction": "Q?", "response": "A."})
    assert "Q?" in s and "A." in s
    s2 = format_instruction_example({"instruction": "Q", "context": "ctx", "response": "A"})
    assert "ctx" in s2


def test_context_encoder_dim_and_vector():
    from ca_fl_llm.context import ClientContext, ContextEncoder
    ctx = ClientContext(client_id="c0", num_examples=10, label_entropy=1.5,
                        domain_id=2, seq_len_mean=24.0, compute_score=0.7,
                        bandwidth_score=0.8, j_score_ema=0.5, rounds_seen=3)
    enc = ContextEncoder()
    v = enc.encode(ctx)
    assert v.shape == (enc.dim,) == (8,)
    assert v.dtype.kind == "f"
