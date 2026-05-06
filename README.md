# Context-Aware Client Selection for Federated LLMs (CA-CS-FL-LLM)

A research codebase for studying **context-aware client selection / adaptation** in federated fine-tuning of Large Language Models, building on the J-score idea introduced in our prior work and porting it to a federated setting using the [Flower](https://flower.ai/) framework.

> **Goal of the experiments.** Demonstrate that *context-aware* variants of standard FL methods (e.g. **Context-Aware LoRA** vs vanilla **LoRA**, **CA-FedAvg** vs **FedAvg**, ...) yield better task quality, faster convergence, and/or better fairness under heterogeneity, as measured by the J-score and standard FL metrics.

---

## Idea in one paragraph

In a federated LLM fine-tuning round, not every client is equally useful for every global update. Clients differ in *data distribution*, *task domain*, *resource budget*, and *answer style*. We compute a per-client **context vector** (data, task, system, behavioral signals) and use it to (i) **select** clients each round, (ii) **weight** their updates, and (iii) **adapt** the local fine-tuning recipe (e.g. LoRA rank, learning rate, prompt). The **J-score** from our prior work is generalized as a per-client utility function and used both as a selection criterion and an evaluation metric.

---

## Baselines and "Context-Aware" variants (planned benchmarks)

The following pairs are implemented or scaffolded so that each *Context-Aware* variant can be compared head-to-head against its vanilla counterpart on the same data split, seeds, and budget.

| # | Vanilla baseline | Context-Aware variant | What "context" adds |
|---|---|---|---|
| 1 | **FedAvg** (McMahan et al., 2017) | **CA-FedAvg** | Context-weighted aggregation |
| 2 | **FedProx** (Li et al., 2020) | **CA-FedProx** | Per-client proximal mu from context |
| 3 | **FedAvgM / FedYogi / FedAdam** (Reddi et al., 2021) | **CA-FedOpt** | Context-modulated server optimizer |
| 4 | **Random client sampling** | **J-score sampling** | Sample clients by J-score utility |
| 5 | **Power-of-Choice** (Cho et al., 2020) | **CA-PoC** | Power-of-choice over J-score |
| 6 | **LoRA** (Hu et al., 2022) | **Context-Aware LoRA (CA-LoRA)** | Per-client rank / scaling from context |
| 7 | **FedIT / FedLLM (LoRA-based FL)** | **CA-FedLLM** | Context-aware LoRA in the FL loop |
| 8 | **Prompt tuning (P-Tuning v2)** | **CA-Prompt** | Context-conditioned soft prompts |
| 9 | **q-FFL / fair FL** | **J-score fair FL** | J-score as fairness regularizer |
| 10 | **Personalized FL (Ditto, pFedMe)** | **CA-Personalized** | Context vector personalization head |

Datasets / tasks (initial draft set):

- **Dolly-15k** (instruction following, heterogeneous categories → natural client partitioning)
- **Alpaca / Alpaca-cleaned** (instruction tuning)
- **MedQA / PubMedQA** (domain heterogeneity)
- **FinQA** (numerical reasoning, finance domain)
- **GSM8K** (math, harder reasoning)
- **MMLU subsets** (evaluation only)
- **SAMSum** (dialogue summarization)
- **WMT en-xx** subsets (multilingual heterogeneity)

Models:

- `EleutherAI/pythia-410m`, `pythia-1b` (small, fast iteration)
- `meta-llama/Llama-3.2-1B-Instruct`, `Llama-3.2-3B-Instruct`
- `Qwen/Qwen2.5-0.5B`, `Qwen2.5-1.5B`
- `microsoft/phi-2`, `phi-3-mini`

(Exact model list will be pinned in `configs/`; this is a draft.)

---

## Repository layout

```
.
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── configs/
│   ├── default.yaml
│   └── benchmarks.yaml
├── src/
│   └── ca_fl_llm/
│       ├── __init__.py
│       ├── client.py
│       ├── server.py
│       ├── data/
│       │   ├── __init__.py
│       │   └── partition.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── lora.py
│       │   └── ca_lora.py
│       ├── strategies/
│       │   ├── __init__.py
│       │   ├── fedavg.py
│       │   ├── fedprox.py
│       │   └── ca_fedavg.py
│       ├── selection/
│       │   ├── __init__.py
│       │   ├── random_selector.py
│       │   ├── power_of_choice.py
│       │   └── j_score_selector.py
│       ├── metrics/
│       │   ├── __init__.py
│       │   └── j_score.py
│       └── context/
│           ├── __init__.py
│           └── encoder.py
├── scripts/
│   ├── run_experiment.py
│   └── compare_baselines.py
└── tests/
    └── test_smoke.py
```

---

## Quickstart

```bash
# 1. Create env (Python 3.10+)
python -m venv .venv && source .venv/bin/activate

# 2a. Synthetic experiment that *actually runs* the real strategy code
#     (no LLM, no GB-scale downloads -- runs in seconds)
pip install numpy scikit-learn matplotlib pyyaml pytest
python scripts/run_synthetic_experiment.py --rounds 30 --seeds 0 1 2 3 4 --alpha 0.1
# -> writes runs/synthetic/results.csv, runs/synthetic/summary.csv,
#    runs/synthetic/results.png

# 2b. Smoke tests (5 fast unit tests for the strategy / metric code)
pytest tests/ -v

# 3. (Heavier) Real LLM federated training -- requires the full deps
pip install -r requirements.txt

# Smoke run with a tiny gpt2 (~1 minute on CPU, downloads ~10 MB):
python scripts/run_llm_experiment.py \
    --model sshleifer/tiny-gpt2 --dataset toy \
    --num-clients 4 --rounds 3 --strategy fedavg --adapter lora

# Real run with pythia-160m on Dolly-15k (CPU minutes -> hours; faster on GPU):
python scripts/run_llm_experiment.py \
    --model EleutherAI/pythia-160m --dataset dolly --max-examples 1000 \
    --num-clients 6 --rounds 5 --strategy ca_fedavg --adapter ca_lora \
    --target-modules query_key_value
```

The runner produces ``runs/llm/<strategy>_<adapter>.csv`` with per-round
metrics including aggregated train loss, eval loss, and (for ca_fedavg)
the mean client J-score used for aggregation weighting. Run the four
strategy x adapter combinations and compare CSVs to reproduce the
"context-aware beats vanilla" story on real LoRA-tuning of an LLM.

### Reading the synthetic experiment output

`run_synthetic_experiment.py` runs four configurations on the same non-IID
data and the same seeds, so the differences are due purely to the
selection / aggregation strategy:

| Method | What's "vanilla" | What's "context-aware" |
|---|---|---|
| FedAvg + Random | aggregation **and** selection | — |
| FedAvg + J-score | aggregation | selection |
| CA-FedAvg + Random | selection | aggregation |
| CA-FedAvg + J-score | — | both |

Numbers reported: global test accuracy, per-class fairness
(``1 - std/mean`` of per-class recall), and the aggregate J-score with
weights `(0.5, 0.3, 0.2)` for `(accuracy, fairness, cost)`.

---

## Status

Draft / work-in-progress. The directory structure, baseline matrix, and J-score metric scaffolding are in place; full Flower simulation and HuggingFace LoRA training loops are stubbed and to be filled in.
