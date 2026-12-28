# Architecture — `causal-do` (`PROTO-V49-01`)

`causal-do` is an interventional causal twin and counterfactual incident attribution engine built with **zero external Python runtime dependencies** and a **Pure Safe Rust (`#![forbid(unsafe_code)]`, zero external crates)** JSON-over-stdio worker (`causal-do-worker`), backed by an exact 1:1 pure-Python fallback. It exposes a Python SDK, CLI (`causal-do`), and stdio MCP server (`causal-do-mcp`).

## Dual-Plane Causal Execution Pipeline

```text
  StructuralCausalModel (DAG) + Observed Incident Trace + Intervention {X: x}
                                   |
                                   v
  +-------------------------------------------------------------------------+
  |  Python Facade & MCP Dispatch (src/causal_do/)                          |
  |  surgery.py (do-Trace)           |  counterfactual.py (Counterfact)     |
  |  backdoor.py (Simpson-Shield)    |  attribution.py (Shapley-Fault)      |
  +----------------------------------+--------------------------------------+
                                     |
                   +-----------------+-----------------+
                   |                                   |
                   v                                   v
  +--------------------------------+  +-------------------------------------+
  |  causal-do-worker              |  |  Pure-Python Stdlib Fallback        |
  |  (Pure Safe Rust, JSON-stdio)  |  |  (1:1 exact deterministic parity)   |
  |  shell=False, 0 unsafe, 0 deps |  |  no NumPy / SciPy / PyTorch         |
  +--------------------------------+  +-------------------------------------+
                   |                                   |
                   +-----------------+-----------------+
                                     |
                                     v
  +-------------------------------------------------------------------------+
  |  Deterministic Result: Interventional Trace / CF Outcome / PN & PS /    |
  |  Minimal Backdoor Adjustment Set / Simpson's Paradox Diagnostic         |
  +-------------------------------------------------------------------------+
```

## Module & Capability Lineage (`src/causal_do/`)

| Capability ID | Idea Name | Tier | Module | Primary Symbols & Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| `CAP-312` | `do-Trace` | GREEN Top-5 ROI #1 | `causal_do.surgery` | `do_surgery()`, Pearl `do(X=x)` DAG graph surgery removing incoming edges to intervened nodes, exact interventional expectations (linear/additive or discrete CPT), and Average Causal Effect (ACE) |
| `CAP-313` | `Counterfact-Replay` | BLUE | `causal_do.counterfactual` | `counterfactual_replay()`, 3-step Pearl Abduction-Action-Prediction recovering exogenous noise `U` from an observed incident trace and replaying counterfactual outcomes |
| `CAP-314` | `Simpson-Shield` | BLUE | `causal_do.backdoor` | Exact Bayes-Ball d-separation, minimal backdoor confounder adjustment set solver, and Simpson's Paradox detector |
| `CAP-315` | `Shapley-Fault` | BLUE | `causal_do.attribution` | Exact interventional Shapley fault attribution with Probability of Necessity (`PN`) and Probability of Sufficiency (`PS`) |
| `PROTO-V49-01` | `causal-do` | Track-1 OSS | `causal_do` | `CausalNode`, `StructuralCausalModel`, CLI (`causal-do`), Pure Safe Rust worker (`rust/Cargo.toml`), and stdio MCP server (`causal-do-mcp`) |

## Core Algorithms

### 1. Pearl Graph Surgery (`surgery.py`)
Given a `StructuralCausalModel` and intervention map `{X: x}`, `do_surgery()` severs all incoming parent edges into every intervened node `X`, fixes `X = x`, propagates expectations in topological order, and computes the resulting interventional distribution and ACE for the target node.

### 2. Three-Step Counterfactual Replay (`counterfactual.py`)
1. **Abduction:** Given an observed incident trace (`observed`), solve for exogenous noise terms `U` under the structural equations of each `CausalNode`.
2. **Action:** Replace the structural equations of intervened nodes with the counterfactual assignment (`intervention`).
3. **Prediction:** Forward-evaluate the mutilated DAG using the recovered `U` values to obtain `cf.counterfactual_outcome`.

### 3. Bayes-Ball d-Separation & Backdoor Adjustment (`backdoor.py`)
Uses exact Bayes-Ball reachability to test conditional independence (`d-separation`) across active paths, identifies minimal backdoor confounder adjustment sets, and flags reversal risks indicative of Simpson's Paradox.

### 4. Interventional Shapley Attribution (`attribution.py`)
Computes exact interventional Shapley contributions across candidate root-cause nodes alongside Pearl's Probability of Necessity (`PN`) and Probability of Sufficiency (`PS`).

## Failure Modes & Effects Analysis (AIAG-VDA FMEA)

| ID | Failure Mode | Effect | S | O | D | AP | Mitigation |
| :--- | :--- | :--- | :-: | :-: | :-: | :-: | :--- |
| CD-01 | Cycle in caller-supplied SCM graph | Non-terminating propagation | 9 | 3 | 2 | High | Validate DAG acyclicity prior to graph surgery |
| CD-02 | Unobserved confounding violates backdoor criterion | Biased causal effect estimate | 9 | 4 | 3 | High | Expose explicit identifiability checks; warn in docs |
| CD-03 | Intervened or target node missing from SCM | `KeyError` or invalid replay | 7 | 4 | 2 | Med | Validate node membership at API/CLI boundary |
| CD-04 | Rust worker binary missing at runtime | Native path unavailable | 5 | 4 | 2 | Low | Transparent 1:1 fallback to pure-Python stdlib engine |
| CD-05 | Command injection risk invoking worker | Arbitrary code execution | 10 | 1 | 1 | Low | Strict `shell=False` JSON-over-stdio subprocess contract |
| CD-06 | Exponential blowup in exact Shapley coalitions | High latency on wide graphs | 6 | 3 | 2 | Low | Document suitability for compact incident SCM DAGs |

## Security & Process Isolation

- **Zero External Rust Crates:** `rust/Cargo.toml` enforces `#![forbid(unsafe_code)]` with zero third-party crate dependencies.
- **No Shell Execution:** Python invokes `causal-do-worker` strictly via JSON-over-stdio with `shell=False`.
- **Zero Python Runtime Dependencies:** Runs on Python `3.10+` stdlib only without `numpy`, `scipy`, `torch`, or `networkx`.

## Operational Verification

```bash
# Editable install + optional Pure Safe Rust worker build
pip install -e .
cargo build --release -j 2 --manifest-path rust/Cargo.toml

# CLI health and capability lineage
causal-do --json doctor
causal-do --json lineage

# Stdio MCP self-test
causal-do-mcp --self-test
```

## Example Structural Flow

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
assert do_surgery(scm, {"cache_miss": 0.0}, target="latency_ms").interventional_expectations["latency_ms"] == 30.0
```

## Related Documentation

- [README](../README.md)
- [Competitive Research](COMPETITIVE_RESEARCH.md)
- [Rust Core](../rust/Cargo.toml)
