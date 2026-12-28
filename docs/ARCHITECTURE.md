# `causal-do` Architecture

## Dual-Plane Design

`causal-do` pairs a zero-dependency Python 3.10+ API/CLI/MCP layer with a Pure Safe Rust (`#![forbid(unsafe_code)]`, 0 external crates) worker (`causal-do-worker`) connected via JSON-over-stdio (`shell=False`).

## Core Modules

- `causal_do.surgery` (`CAP-312`, `do-Trace`): DAG graph surgery removing incoming edges to intervened nodes; computes interventional distributions and ACE.
- `causal_do.counterfactual` (`CAP-313`, `Counterfact-Replay`): 3-step Pearl Abduction-Action-Prediction recovering exogenous noise `U`.
- `causal_do.backdoor` (`CAP-314`, `Simpson-Shield`): Exact Bayes-Ball d-separation, minimal backdoor adjustment set solver, Simpson's Paradox detector.
- `causal_do.attribution` (`CAP-315`, `Shapley-Fault`): Exact interventional Shapley fault attribution with `PN` and `PS`.

## Parity & Failure Modes (FMEA)

| Failure Mode | Mitigation |
| :--- | :--- |
| Rust worker unavailable | Automatic 1:1 pure-Python fallback |
| Shell injection risk | Strict `shell=False` JSON-over-stdio protocol |
| Unobserved confounding | Documented identifiability boundary in `When NOT to Use` |

## System Topology & Dual-Plane Pipeline

```text
+-----------------------+     +----------------------------+     +-----------------------+
|  Input Payload / CLI  | --> |  Validation & Parsing      | --> |  Structured Receipt   |
|  Files / stdin / MCP  |     |  Deterministic Gate Rules  |     |  JSON / SARIF / Exit  |
+-----------------------+     +----------------------------+     +-----------------------+
                                           |
  -> Rust Worker (`rust/`, `#![forbid(unsafe_code)]`) / 1:1 Python Fallback
                                           v
                              +----------------------------+
                              |  Evidence & Audit Output   |
                              |  Zero Implicit Side-Effect |
                              +----------------------------+
```

## Module Layout

- `docs/` — Repository module directory.
- `examples/` — Repository module directory.
- `rust/` — Repository module directory.
- `scripts/` — Repository module directory.
- `src/` — Repository module directory.
- `tests/` — Repository module directory.

## Execution Flow & Invariants

1. **Deterministic Input Normalization:** Every input payload is normalized prior to evaluation so repeated runs produce identical digests and exit codes.
2. **Local-First Execution Boundary:** Core checks run offline in CI/CD without mandatory external cloud API calls or hidden network egress.
3. **Explicit Exit-Code Contract:** Exit `0` indicates conformance; non-zero exits signal actionable rule violations or malformed input.
4. **Read-Only Audit Default:** Inspection and validation commands never mutate source artifacts in place unless an explicit write flag is passed.
5. **Bounded Output Budget:** Machine-facing CLI/MCP payloads respect deterministic character ceilings suitable for agent hook consumption.
6. **Zero Implicit Secrets:** Reports redact or omit sensitive credential material from diagnostic output.
7. **Schema & Spec Alignment:** Behavioral rules mirror `docs/spec.md` (where present) and `README.md` CLI/API contracts.
8. **Fallback Parity:** Optional accelerated backends maintain exact behavioral parity with the pure-Python path.

## AIAG-VDA FMEA Failure Mode Matrix

| Failure Mode | Potential Effect | Severity | Occurrence | Detection | Mitigation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Malformed input payload | Crash or ambiguous exit code | High | Medium | High | Strict schema/type validation before rule evaluation |
| Rule drift between docs and code | False pass or false fail in CI | High | Low | Medium | Automated test suite + `docs/spec.md` alignment |
| Silent truncation of diagnostic output | Hidden critical violation | High | Low | High | Deterministic bounded summaries with explicit counts |
| Non-deterministic ordering of findings | Flaky diffs in PR checks | Medium | Low | High | Stable sorted output keys and deterministic hashing |
| Missing optional accelerator binary | Broken local/CI invocation | Medium | Medium | High | Automatic pure-Python fallback path |
| Misuse outside domain scope | Over-trusting static checks | Medium | Medium | Medium | Explicit `When NOT to Use` section in `README.md` |
| Unbounded input size / DoS | Excessive CPU or RAM usage | High | Low | Medium | Streaming or bounded size guards on input files |
| Stale rule catalog / standard edition | Regulatory or policy mismatch | High | Medium | Medium | Versioned catalog metadata & `CHANGELOG.md` tracking |

## Performance & Operational Notes

- **Cold Start:** Designed for fast single-invocation CLI execution inside pre-commit hooks and CI runners.
- **Memory Profile:** Bounded memory footprint proportional to the active input artifact size.
- **Concurrency:** Stateless per-invocation checks can run safely in parallel across disjoint files or repositories.
- **Observability:** Structured JSON / SARIF outputs integrate cleanly with GitHub Code Scanning and automated release gates.

## Verification Gates

Run the repository's native test and static-check toolchain before releasing:

```bash
# Example verification sequence (adapt to repo extras)
pytest -q
ruff check .
```

- Confirm `README.md`, `docs/ARCHITECTURE.md`, and `docs/COMPETITIVE_RESEARCH.md` agree on CLI flags and scope.
- Confirm no secrets, private tokens, or unredacted customer payloads exist in fixtures or examples.
- Track `causal-do` (oss track) license compliance per `LICENSE` and any commercial companion terms.
