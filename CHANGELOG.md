# Changelog

## [0.1.1] - 2026-12-12

### Changed
- Standardized CI matrix, packaging floors, 5-tier smoke tests, and release hygiene.

## 0.1.0 (2026-12-10)

- Initial standalone OSS release of `causal-do` (`PROTO-V49-01`).
- Interventional Causal Twin & Counterfactual Incident Attribution Engine (`BWI-312`..`BWI-315`).
- `surgery.py`: SCM DAG graph surgery (`do(X=x)`), interventional distributions, and Average Causal Effect (ACE).
- `counterfactual.py`: Pearl 3-step Abduction-Action-Prediction counterfactual incident replay.
- `backdoor.py`: Exact Bayes-Ball d-separation, minimal backdoor adjustment set solver, and Simpson's Paradox shield.
- `attribution.py`: Interventional Shapley fault attribution and Probability of Necessity (PN) / Sufficiency (PS).
- Pure Safe Rust worker (`causal-do-worker`, `#![forbid(unsafe_code)]`, 0 external crates) with 1:1 Python fallback.
- CLI (`causal-do`) and zero-dependency Stdio JSON-RPC 2.0 MCP server (`causal-do-mcp`).
