# Competitive Research — `causal-do` (`PROTO-V49-01`)

## Executive Summary

`causal-do` targets **deterministic interventional and counterfactual incident attribution** over compact Structural Causal Models (SCMs) with zero external Python runtime dependencies, a Pure Safe Rust (`#![forbid(unsafe_code)]`) JSON-over-stdio worker, and a built-in stdio MCP server (`causal-do-mcp`). By contrast, the leading open-source Python causal libraries—**`py-why/dowhy`** (~8.5k stars), **`py-why/EconML`** (~4.9k stars), **`uber/causalml`** (~6.1k stars), and **`pgmpy/pgmpy`** (~3.4k stars)—require heavy scientific Python stacks (`NumPy`, `SciPy`, `scikit-learn`, `NetworkX`, or `PyTorch`) and focus primarily on observational effect estimation, heterogeneous treatment effects (CATE), uplift modeling, or Bayesian network discovery rather than zero-dependency agentic incident replay.

## Key Research Findings

1. **`DoWhy` Formalizes the 4-Step Model-Identify-Estimate-Refute Workflow (`py-why/dowhy`):** Backed by the PyWhy / Microsoft ecosystem (~8.5k GitHub stars, `https://github.com/py-why/dowhy`), DoWhy bridges graphical models and potential outcomes with strong automated refutation tests (placebo treatments, random common causes). It does not ship a zero-dependency Rust worker or a stdio MCP server for real-time agent incident attribution.
2. **`EconML` Specializes in Econometric Causal ML & CATE (`py-why/EconML`):** Microsoft Research's EconML (~4.9k stars, `https://github.com/py-why/EconML`) excels at Double Machine Learning (DML), Causal Forests, Orthogonal Random Forests, and Deep IV on high-dimensional observational datasets. It assumes causal identification has already been established via a DAG.
3. **`CausalML` Targets Production Uplift Modeling (`uber/causalml`):** Built by Uber (~6.1k stars, `https://github.com/uber/causalml`), CausalML optimizes marketing/personalization uplift via tree-based learners (X-learner, R-learner, Uplift Random Forests). It is not designed for Pearl 3-step Abduction-Action-Prediction counterfactual incident replay.
4. **`pgmpy` Anchors Probabilistic Graphical Models & Causal Discovery (`pgmpy/pgmpy`):** NumFOCUS-affiliated `pgmpy` (~3.4k stars, `https://github.com/pgmpy/pgmpy`) provides Bayesian Networks, structural equation modeling, and causal discovery algorithms (PC, GES) with a `scikit-learn`-style API. It carries a substantial scientific dependency footprint.
5. **R Ecosystem (`dagitty`, `causaleffect`, `EValue`) Sets the Statistical Reference Bar:** `dagitty` provides d-separation and backdoor/frontdoor adjustment sets; `causaleffect` implements Shpitser-Pearl complete do-calculus identification with latent confounders; and `EValue` implements VanderWeele & Ding's (2017) sensitivity bound for unmeasured confounding (`https://cran.r-project.org/package=EValue`).
6. **Recent 2023–2025 Causal Research Couples DAGs with Sensitivity & Agent Reasoning:** Recent arXiv literature explores robustness under misspecified DAGs, doubly robust sensitivity bounds integrated with DML, and "causalizing" multi-step LLM Chain-of-Thought reasoning so agent post-mortems follow interventional dependencies rather than surface correlations (`https://arxiv.org/list/stat.ME/recent`).

## Competitor Profiles

### 1. `DoWhy` (`py-why/dowhy`)
- **Primary focus:** End-to-end 4-step causal inference (Model, Identify, Estimate, Refute) (~8.5k stars, `https://github.com/py-why/dowhy`).
- **Strengths:** Unifies DAGs with potential outcomes, integrates `EconML`/`CausalML` estimators, and provides mature placebo/robustness refutation tests.
- **Limitations vs `causal-do`:** Heavy Python dependency stack (`NumPy`, `SciPy`, `NetworkX`); no zero-crate Rust worker or built-in stdio MCP server.

### 2. `EconML` (`py-why/EconML`)
- **Primary focus:** Heterogeneous Treatment Effects (CATE) via Causal ML and econometrics (~4.9k stars, `https://github.com/py-why/EconML`).
- **Strengths:** State-of-the-art DML, Causal Forests, Orthogonal Random Forests, and confidence-interval inference on high-dimensional data.
- **Limitations vs `causal-do`:** Assumes identification is done externally; focused on statistical ML estimation rather than deterministic SCM counterfactual replay.

### 3. `CausalML` (`uber/causalml`)
- **Primary focus:** Uplift modeling for marketing and personalization (~6.1k stars, `https://github.com/uber/causalml`).
- **Strengths:** Battle-tested meta-learners (X-learner, R-learner) and Uplift Random Forests for large-scale targeting.
- **Limitations vs `causal-do`:** Domain-specialized for uplift estimation rather than Pearl `do()` graph surgery or Shapley fault attribution (`PN`/`PS`).

### 4. `pgmpy` (`pgmpy/pgmpy`)
- **Primary focus:** Probabilistic graphical models, Bayesian Networks, and causal discovery (~3.4k stars, `https://github.com/pgmpy/pgmpy`).
- **Strengths:** Broad structure-learning algorithms (PC, GES), parameter learning, and `scikit-learn`-like ergonomics.
- **Limitations vs `causal-do`:** Larger dependency tree; not packaged as a zero-dep stdio MCP worker with `shell=False` isolation.

### 5. R Causal Suite (`dagitty`, `causaleffect`, `EValue`)
- **Primary focus:** Academic causal identification, do-calculus, and sensitivity analysis (`https://cran.r-project.org/package=EValue`).
- **Strengths:** Complete Shpitser-Pearl identification with latent variables and gold-standard VanderWeele E-value bounds.
- **Limitations vs `causal-do`:** Requires R runtime; not designed for Python CLI/MCP agent integration.

## Multi-Dimensional Comparison Matrix

| Dimension | `causal-do` | `py-why/dowhy` | `py-why/EconML` | `uber/causalml` | `pgmpy/pgmpy` | R (`dagitty`/`EValue`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pearl `do(X=x)` Graph Surgery** | Yes (`do-Trace`) | Yes | No (assumes ID) | No | Yes | Yes (`causaleffect`) |
| **3-Step Counterfactual Replay** | Yes (`Counterfact-Replay`) | Partial | No | No | Partial | No |
| **Bayes-Ball d-Separation & Backdoor** | Yes (`Simpson-Shield`) | Yes | No | No | Yes | Yes (`dagitty`) |
| **Interventional Shapley Attribution (`PN`/`PS`)** | Yes (`Shapley-Fault`) | No | No | No | No | No |
| **Double ML / Causal Forests (CATE)** | No | Via EconML | Yes | Partial | No | Separate pkgs |
| **Uplift Modeling at Scale** | No | Via CausalML | Partial | Yes | No | Separate pkgs |
| **Zero-Crate Safe Rust Worker** | Yes (`#![forbid(unsafe_code)]`) | No | No | No | No | No |
| **Built-In Stdio MCP Server** | Yes (`causal-do-mcp`) | No | No | No | No | No |
| **Zero Python Runtime Deps** | Yes (`stdlib`) | No | No | No | No | N/A (R) |
| **Causal Discovery from Raw Data** | No (requires DAG) | Limited | No | No | Yes (PC/GES) | Limited |

## When Competitors Are Strictly Superior

- **Choose `py-why/dowhy`** when you want an end-to-end observational study pipeline with rich statistical estimators and automated placebo/random-common-cause refutation checks.
- **Choose `py-why/EconML`** when estimating Heterogeneous Treatment Effects (CATE) with confidence intervals on high-dimensional tabular data using Double Machine Learning or Causal Forests.
- **Choose `uber/causalml`** when building large-scale marketing, pricing, or personalization uplift models.
- **Choose `pgmpy/pgmpy`** when you need to discover DAG structure directly from observational data using PC or GES algorithms or fit complex Bayesian Networks.
- **Choose R's `dagitty`, `causaleffect`, and `EValue`** when conducting academic biostatistics or epidemiological research requiring complete Shpitser-Pearl latent-variable identification and formal VanderWeele E-value sensitivity bounds.

## Detailed Domain Trade-Offs

### Compact Incident SCMs vs. High-Dimensional Statistical Estimation
`causal-do` intentionally requires an explicit `StructuralCausalModel` DAG rather than discovering edges from noisy high-dimensional datasets. That trade-off enables **exact, deterministic, zero-dependency** `do()` surgery, 3-step counterfactual replay, and Shapley `PN`/`PS` attribution inside CI pipelines and stdio MCP agent loops—even in air-gapped environments where `PyTorch` or `SciPy` cannot be installed.

### Offline Determinism vs. Randomized Controlled Trials
No causal graph library can overcome unmeasured confounding that violates backdoor or frontdoor identifiability. When critical business or clinical decisions depend on causal claims without a verified DAG, randomized controlled trials (RCTs) and formal sensitivity analyses remain mandatory.

## Primary Sources

- `py-why/dowhy`: https://github.com/py-why/dowhy
- `py-why/EconML`: https://github.com/py-why/EconML
- `uber/causalml`: https://github.com/uber/causalml
- `pgmpy/pgmpy`: https://github.com/pgmpy/pgmpy
- `EValue` (CRAN, VanderWeele & Ding 2017): https://cran.r-project.org/package=EValue
- `causaleffect` (CRAN, Shpitser-Pearl do-calculus): https://cran.r-project.org/package=causaleffect
- arXiv Statistics Methodology (`stat.ME`): https://arxiv.org/list/stat.ME/recent

## Frequently Asked Questions

- **Can `causal-do` discover a causal DAG automatically from raw CSV data?** No. `causal-do` takes an explicit `StructuralCausalModel` DAG. Use `pgmpy/pgmpy` (PC, GES) for causal discovery from observational data.
- **How does `causal-do` handle potential unobserved confounding?** `Simpson-Shield` (`causal_do.backdoor`) implements Bayes-Ball d-separation and minimal backdoor adjustment set solving. When unobserved confounding violates backdoor/frontdoor identifiability, pair with R's `EValue` sensitivity analysis or run randomized controlled trials.
- **Why use a Pure Safe Rust JSON-over-stdio worker instead of PyO3 bindings?** A standalone `shell=False` JSON-over-stdio worker (`causal-do-worker`) compiles with zero external Rust crates, avoids ABI/wheel matrix churn, isolates native execution, and falls back cleanly to exact 1:1 pure-Python stdlib code.
- **Is `causal-do` suitable for high-dimensional CATE or marketing uplift?** No. Use `py-why/EconML` for Double ML / Causal Forests and `uber/causalml` for production uplift modeling.

## Decision Summary

| Primary Goal | Recommended Tool | Why |
| :--- | :--- | :--- |
| Deterministic SCM `do()` surgery, counterfactual replay & `PN`/`PS` via CLI/MCP | `causal-do` | Zero Python deps, pure-safe Rust worker, built-in MCP server |
| End-to-end 4-step observational causal study with refutation tests | `py-why/dowhy` | Mature Model-Identify-Estimate-Refute framework |
| High-dimensional CATE with Double ML / Causal Forests | `py-why/EconML` | Confidence intervals & econometric ML estimators |
| Large-scale marketing/personalization uplift modeling | `uber/causalml` | Production tree-based uplift learners |
| Causal discovery (PC/GES) & Bayesian Networks | `pgmpy/pgmpy` | Broad PGM structure & parameter learning |
| Complete latent-variable do-calculus & E-value sensitivity | R (`dagitty`/`causaleffect`/`EValue`) | Reference academic biostatistics suite |

## Research Methodology

- Competitor capabilities, approximate GitHub stars, and primary links were verified via targeted web searches.
- All `causal-do` capability IDs (`CAP-312`..`CAP-315`), module paths (`surgery.py`, `counterfactual.py`, `backdoor.py`, `attribution.py`), and symbols (`CausalNode`, `StructuralCausalModel`, `do_surgery`, `counterfactual_replay`) reflect the repository's `README.md`.
- Zero unverified benchmark figures or synthetic speedups are claimed in this document.

## Layer-by-Layer Positioning Summary

| Layer | `causal-do` Role | Complementary External Tool |
| :--- | :--- | :--- |
| DAG Specification & Surgery | `CausalNode`, `StructuralCausalModel`, `do_surgery()` | `dagitty` for interactive visual DAG editing |
| Counterfactual Incident Replay | 3-step Pearl Abduction-Action-Prediction (`counterfactual_replay()`) | `py-why/dowhy` for observational refutation studies |
| Confounder Adjustment | Bayes-Ball d-separation & minimal backdoor solver (`Simpson-Shield`) | `causaleffect` (R) for latent-variable identification |
| Fault Attribution | Exact interventional Shapley attribution with `PN` / `PS` | Application tracing (OpenTelemetry) for raw logs |
| Unmeasured Confounding Bounds | Explicitly documented identifiability boundary | `EValue` (R) for VanderWeele sensitivity bounds |

## Maintenance & Re-Audit Cadence

1. Re-check GitHub star counts and release status for `py-why/dowhy`, `py-why/EconML`, `uber/causalml`, and `pgmpy/pgmpy` annually.
2. Track emerging arXiv `stat.ME` sensitivity-analysis methods for misspecified DAGs and continuous interventions.
3. Verify `causal-do-worker` (`#![forbid(unsafe_code)]`) stays strictly zero-crate and `shell=False` across future Rust toolchains.
4. Keep `causal-do --json doctor` and `causal-do-mcp --self-test` green after any change to `surgery.py`, `counterfactual.py`, `backdoor.py`, or `attribution.py`.

## Related Documentation

- [README](../README.md)
- [Architecture](ARCHITECTURE.md)
- [Rust Core](../rust/Cargo.toml)
- [License](../LICENSE)
- [Notice](../NOTICE)
