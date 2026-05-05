"""Context-aware federated LLM fine-tuning (J-score, Flower).

This package is organized as:
    - data/        partitioning + dataloaders
    - models/      LoRA / CA-LoRA / prompt adapters
    - strategies/  Flower server strategies (FedAvg, FedProx, CA-FedAvg, ...)
    - selection/   Client selection (random, power-of-choice, J-score)
    - metrics/     Evaluation metrics, including the J-score
    - context/     Per-client context vector encoder

The package is in DRAFT state — the public surface is intentionally small and
many functions are stubs that raise NotImplementedError on purpose so that
each piece can be filled in independently.
"""

__version__ = "0.0.1"
