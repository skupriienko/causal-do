# causal-do Architecture

## Overview

`causal-do` (`PROTO-V49-01`) separates structural graph operations from causal inference workloads using a two-layer design:

1. **Pure Safe Rust Graph Core (`causal-do-worker`)**:
   - Compiled with `#![forbid(unsafe_code)]` and zero external crates.
   - Implements deterministic Kahn topological sorting (`BTreeSet` lexicographical tie-breaking), `do(X=x)` DAG graph surgery, exact Bayes-Ball d-separation, and canonical FNV-1a 64-bit DAG hashing.
   - Communicates via line-delimited JSON-over-stdio (`shell=False`) with an exact 1:1 Python fallback when the release binary is absent.

2. **Deterministic Python Causal Engine (`src/causal_do/`)**:
   - `surgery.py` (`BWI-312`): Graph surgery, linear/additive and discrete CPT interventional distributions, and Average Causal Effect (ACE).
   - `counterfactual.py` (`BWI-313`): Pearl 3-step Abduction-Action-Prediction for counterfactual incident replay.
   - `backdoor.py` (`BWI-314`): Backdoor criterion validation, minimal adjustment set solver, and Simpson's Paradox detector.
   - `attribution.py` (`BWI-315`): Exact interventional Shapley fault attribution and Probability of Necessity (PN) / Sufficiency (PS).

## Data Flow

```text
SCM Spec / Incident Trace
   │
   ├──► rust_core.bridge (causal-do-worker JSON-over-stdio, shell=False)
   │         │ (or 1:1 pure-Python fallback)
   │         ▼
   │    [Mutilated DAG, Topo Order, d-Separation, FNV-1a Hash]
   │
   └──► causal_do.{surgery, counterfactual, backdoor, attribution}
             │
             ▼
        CLI (--json) / Stdio JSON-RPC 2.0 MCP Server
```
