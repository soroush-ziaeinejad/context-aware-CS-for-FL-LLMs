"""Dataset partitioning for federated experiments.

Implements three schemes:
  - iid       : random equal-size split
  - dirichlet : non-IID label-skewed split (alpha controls heterogeneity)
  - by_category : split by an explicit categorical column (e.g. Dolly's
                  ``category`` field, MedQA specialty, MMLU subject)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class PartitionConfig:
    scheme: str = "iid"
    num_clients: int = 10
    alpha: float = 0.3
    category_column: str | None = None
    seed: int = 0


def _iid_split(n: int, num_clients: int, rng: np.random.Generator) -> list[list[int]]:
    idx = np.arange(n)
    rng.shuffle(idx)
    return [list(part) for part in np.array_split(idx, num_clients)]


def _dirichlet_split(
    labels: Sequence[Any],
    num_clients: int,
    alpha: float,
    rng: np.random.Generator,
) -> list[list[int]]:
    labels_arr = np.asarray(labels)
    classes = np.unique(labels_arr)
    client_idx: list[list[int]] = [[] for _ in range(num_clients)]
    for c in classes:
        idx_c = np.where(labels_arr == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet([alpha] * num_clients)
        cuts = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        for i, part in enumerate(np.split(idx_c, cuts)):
            client_idx[i].extend(part.tolist())
    return client_idx


def _category_split(
    categories: Sequence[Any],
    num_clients: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    cats = list(dict.fromkeys(categories))  # preserve order
    client_idx: list[list[int]] = [[] for _ in range(num_clients)]
    for i, cat in enumerate(cats):
        target = i % num_clients
        for j, c in enumerate(categories):
            if c == cat:
                client_idx[target].append(j)
    for part in client_idx:
        rng.shuffle(part)
    return client_idx


def partition_dataset(
    dataset,
    config: PartitionConfig,
    *,
    label_column: str | None = None,
) -> list[list[int]]:
    """Returns a list of index lists, one per client."""
    rng = np.random.default_rng(config.seed)
    n = len(dataset)
    scheme = config.scheme.lower()
    if scheme == "iid":
        return _iid_split(n, config.num_clients, rng)
    if scheme == "dirichlet":
        if label_column is None:
            raise ValueError("dirichlet partition requires label_column")
        labels = dataset[label_column]
        return _dirichlet_split(labels, config.num_clients, config.alpha, rng)
    if scheme == "by_category":
        col = config.category_column or label_column
        if col is None:
            raise ValueError("by_category partition requires category_column")
        return _category_split(dataset[col], config.num_clients, rng)
    raise ValueError(f"Unknown partition scheme: {config.scheme}")
