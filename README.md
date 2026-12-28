# causal-do

**Interventional Causal Twin & Counterfactual Incident Attribution Engine** (`PROTO-V49-01`).

`causal-do` is a zero-dependency Python 3.10+ library, CLI, and Stdio MCP server backed by a Pure Safe Rust (`#![forbid(unsafe_code)]`, 0 external crates) graph-surgery and d-separation worker. It answers interventional (*"what happens if we change X?"*), counterfactual (*"would the incident have happened had X been healthy?"*), and attribution (*"which root cause drove the failure?"*) questions deterministically.

## Features

- **`do-Trace` (`surgery.py`)**: Pearl `do(X=x)` DAG graph surgery removing incoming edges to intervened nodes, computing exact interventional distributions (linear/additive or discrete CPT) and Average Causal Effect (ACE).
- **`Counterfact-Replay` (`counterfactual.py`)**: 3-step Pearl Abduction-Action-Prediction recovering exogenous noise `U` from an observed incident trace and replaying counterfactual outcomes.
- **`Simpson-Shield` (`backdoor.py`)**: Exact Bayes-Ball d-separation, minimal backdoor confounder adjustment set solver, and Simpson's Paradox detector.
- **`Shapley-Fault` (`attribution.py`)**: Exact interventional Shapley fault attribution with Probability of Necessity (`PN`) and Probability of Sufficiency (`PS`).
- **Pure Safe Rust Core**: `causal-do-worker` (`#![forbid(unsafe_code)]`) communicates over JSON-over-stdio (`shell=False`) with an exact 1:1 pure-Python fallback.

## Capability Lineage (`PROTO-V49-01`)

| Capability ID | Idea Name | Tier | Module | Capability |
| :--- | :--- | :--- | :--- | :--- |
| `CAP-312` | `do-Trace` | GREEN Top-5 ROI #1 | `causal_do.surgery` | SCM DAG graph surgery (`do(X=x)`), interventional distribution, and ACE |
| `CAP-313` | `Counterfact-Replay` | BLUE | `causal_do.counterfactual` | 3-step Pearl Abduction-Action-Prediction counterfactual incident replay |
| `CAP-314` | `Simpson-Shield` | BLUE | `causal_do.backdoor` | Bayes-Ball d-separation, minimal backdoor adjustment solver, Simpson's Paradox shield |
| `CAP-315` | `Shapley-Fault` | BLUE | `causal_do.attribution` | Interventional Shapley fault attribution, PN, and PS |

## Installation

```bash
pip install -e .
```

Optional: build the Pure Safe Rust worker for native acceleration:

```bash
cargo build --release -j 2 --manifest-path rust/Cargo.toml
```

## Quickstart

```python
from causal_do import CausalNode, StructuralCausalModel, do_surgery, counterfactual_replay

scm = StructuralCausalModel(
    nodes={
        "load": CausalNode(name="load", intercept=1.0),
        "cache_miss": CausalNode(name="cache_miss", parents=("load",), weights={"load": 0.5}),
        "latency_ms": CausalNode(
            name="latency_ms",
            parents=("load", "cache_miss"),
            weights={"load": 10.0, "cache_miss": 80.0},
            intercept=20.0,
        ),
    }
)

trace = do_surgery(scm, {"cache_miss": 0.0}, target="latency_ms")
print(trace.interventional_expectations["latency_ms"])  # 30.0

cf = counterfactual_replay(
    scm,
    observed={"load": 3.0, "cache_miss": 2.5, "latency_ms": 270.0},
    intervention={"cache_miss": 0.5},
    target="latency_ms",
)
print(cf.counterfactual_outcome)  # 110.0
```

## CLI & MCP Server

```bash
causal-do --json doctor
causal-do --json lineage
causal-do-mcp --self-test
```

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## When NOT to Use

- Do **not** use `causal-do` for high-dimensional continuous deep-learning causal discovery on raw pixel/text embeddings without a known structural DAG.
- Do **not** use `causal-do` as a replacement for randomized controlled trials when unobserved confounding violates backdoor/frontdoor identifiability.
