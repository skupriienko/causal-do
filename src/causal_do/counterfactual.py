"""BWI-313 (Counterfact-Replay): Pearl 3-step Abduction-Action-Prediction engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .rust_core import rust_graph_surgery
from .surgery import StructuralCausalModel


@dataclass(frozen=True)
class CounterfactualResult:
    """Result of a 3-step Pearl Abduction-Action-Prediction counterfactual replay."""

    observed: dict[str, float]
    abducted_noise: dict[str, float]
    intervention: dict[str, float]
    counterfactual: dict[str, float]
    target: str
    observed_outcome: float
    counterfactual_outcome: float
    delta: float
    dag_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Convert result to a JSON-serializable dictionary."""
        return {
            "observed": dict(self.observed),
            "abducted_noise": dict(self.abducted_noise),
            "intervention": dict(self.intervention),
            "counterfactual": dict(self.counterfactual),
            "target": self.target,
            "observed_outcome": self.observed_outcome,
            "counterfactual_outcome": self.counterfactual_outcome,
            "delta": self.delta,
            "dag_hash": self.dag_hash,
        }


def abduct_noise(
    scm: StructuralCausalModel,
    observed: dict[str, float],
    *,
    use_rust: bool = True,
) -> tuple[dict[str, float], dict[str, float]]:
    """Step 1 (Abduction): Recover exogenous noise U consistent with observed trace."""
    order = scm.topo_order(use_rust=use_rust)
    resolved: dict[str, float] = {}
    noise: dict[str, float] = {}

    for n in order:
        node = scm.nodes[n]
        pa_vals = {p: resolved[p] for p in node.parents}
        deterministic_part = node.evaluate(pa_vals, noise=0.0)
        if n in observed:
            obs_val = float(observed[n])
            resolved[n] = obs_val
            noise[n] = obs_val - deterministic_part
        else:
            noise[n] = node.noise_mean
            resolved[n] = deterministic_part + node.noise_mean

    return noise, resolved


def counterfactual_replay(
    scm: StructuralCausalModel,
    observed: dict[str, float],
    intervention: dict[str, float],
    target: str,
    *,
    use_rust: bool = True,
) -> CounterfactualResult:
    """Run Pearl 3-step Abduction-Action-Prediction on an incident trace."""
    if target not in scm.nodes:
        raise ValueError(f"target node '{target}' not found in SCM")
    for k in intervention:
        if k not in scm.nodes:
            raise ValueError(f"intervened node '{k}' not found in SCM")

    # 1. Abduction
    noise, resolved_obs = abduct_noise(scm, observed, use_rust=use_rust)

    # 2. Action (graph surgery)
    _, order, d_hash = rust_graph_surgery(
        scm.node_names, scm.edges, sorted(intervention.keys()), use_rust=use_rust
    )

    # 3. Prediction
    cf_values: dict[str, float] = {}
    for n in order:
        if n in intervention:
            cf_values[n] = float(intervention[n])
        else:
            node = scm.nodes[n]
            pa_vals = {p: cf_values[p] for p in node.parents}
            cf_values[n] = node.evaluate(pa_vals, noise=noise[n])

    obs_y = float(resolved_obs[target])
    cf_y = float(cf_values[target])
    return CounterfactualResult(
        observed=resolved_obs,
        abducted_noise=noise,
        intervention={k: float(v) for k, v in intervention.items()},
        counterfactual=cf_values,
        target=target,
        observed_outcome=obs_y,
        counterfactual_outcome=cf_y,
        delta=cf_y - obs_y,
        dag_hash=d_hash,
    )
