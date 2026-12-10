# causal-do Specification (`PROTO-V49-01`)

## 1. Purpose

`causal-do` is a zero-dependency Python + Pure Safe Rust engine for interventional causal inference, counterfactual incident replay, backdoor confounder adjustment, and Shapley fault attribution.

## 2. BWI Lineage (`PROTO-V49-01`)

| BWI ID | Module | Capability |
| :--- | :--- | :--- |
| `BWI-312` | `causal_do.surgery` | `do-Trace`: SCM DAG graph surgery, interventional distributions, Average Causal Effect (ACE) |
| `BWI-313` | `causal_do.counterfactual` | `Counterfact-Replay`: Pearl 3-step Abduction-Action-Prediction counterfactual incident replay |
| `BWI-314` | `causal_do.backdoor` | `Simpson-Shield`: Bayes-Ball d-separation, minimal backdoor adjustment set solver, Simpson's Paradox detection |
| `BWI-315` | `causal_do.attribution` | `Shapley-Fault`: Interventional Shapley fault attribution, Probability of Necessity (PN) & Sufficiency (PS) |

## 3. Architectural Invariants

- **Zero external runtime dependencies**: Pure Python 3.10+ standard library and Pure Safe Rust (`#![forbid(unsafe_code)]`, 0 external crates).
- **Deterministic outputs**: Topological ordering, tie-breaking, and floating-point aggregations are 100% deterministic.
- **Exact 1:1 Rust/Python parity**: Graph surgery, topological sort, d-separation, and FNV-1a structural hashing produce identical results in `causal-do-worker` and Python fallback.
- **No shell injection**: Subprocess calls use `shell=False` with explicit argument lists.
