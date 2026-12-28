"""CAP-312 (do-Trace): SCM DAG graph surgery, interventional distributions, and ACE."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .rust_core import rust_graph_surgery, topo_sort


@dataclass(frozen=True)
class CausalNode:
    """Single node in a Structural Causal Model (linear/additive, callable, or discrete CPT)."""

    name: str
    parents: tuple[str, ...] = ()
    weights: dict[str, float] = field(default_factory=dict)
    intercept: float = 0.0
    noise_mean: float = 0.0
    equation: Callable[[dict[str, float], float], float] | None = None
    states: tuple[Any, ...] = ()
    cpt: dict[tuple[Any, ...], dict[Any, float]] | None = None

    def evaluate(self, parent_values: dict[str, float], noise: float | None = None) -> float:
        """Evaluate structural equation f_i(pa_i, u_i) deterministically."""
        u = self.noise_mean if noise is None else noise
        if self.equation is not None:
            return float(self.equation(parent_values, u))
        total = self.intercept + u
        for p in self.parents:
            total += self.weights.get(p, 0.0) * parent_values[p]
        return float(total)

    def to_dict(self) -> dict[str, Any]:
        """Serialize node specification to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "name": self.name,
            "parents": list(self.parents),
            "weights": dict(self.weights),
            "intercept": self.intercept,
            "noise_mean": self.noise_mean,
        }
        if self.states:
            out["states"] = list(self.states)
        if self.cpt is not None:
            out["cpt"] = {
                "|".join(str(k) for k in key): dict(dist) for key, dist in self.cpt.items()
            }
        return out


@dataclass
class StructuralCausalModel:
    """Directed Acyclic Structural Causal Model supporting graph surgery and interventions."""

    nodes: dict[str, CausalNode]

    @property
    def node_names(self) -> list[str]:
        """Return sorted node names."""
        return sorted(self.nodes.keys())

    @property
    def edges(self) -> list[tuple[str, str]]:
        """Return sorted list of directed edges (parent, child)."""
        result: list[tuple[str, str]] = []
        for child, node in self.nodes.items():
            for parent in node.parents:
                result.append((parent, child))
        return sorted(set(result))

    def topo_order(self, *, use_rust: bool = True) -> list[str]:
        """Return deterministic topological order of nodes."""
        return topo_sort(self.node_names, self.edges, use_rust=use_rust)

    @classmethod
    def from_dict(cls, spec: dict[str, Any]) -> StructuralCausalModel:
        """Construct an SCM from a JSON-serializable dictionary."""
        raw_nodes = spec.get("nodes", {})
        nodes: dict[str, CausalNode] = {}
        if isinstance(raw_nodes, list):
            items = [(str(item["name"]), item) for item in raw_nodes]
        elif isinstance(raw_nodes, dict):
            items = [(str(k), v) for k, v in raw_nodes.items()]
        else:
            raise TypeError("'nodes' must be a dict or list")

        for name, cfg in items:
            parents = tuple(str(p) for p in cfg.get("parents", ()))
            weights = {str(k): float(v) for k, v in cfg.get("weights", {}).items()}
            intercept = float(cfg.get("intercept", 0.0))
            noise_mean = float(cfg.get("noise_mean", 0.0))
            states = tuple(cfg.get("states", ()))
            raw_cpt = cfg.get("cpt")
            cpt: dict[tuple[Any, ...], dict[Any, float]] | None = None
            if isinstance(raw_cpt, dict):
                cpt = {}
                for key_str, dist in raw_cpt.items():
                    if not parents:
                        key_tuple: tuple[Any, ...] = ()
                    else:
                        parts = str(key_str).split("|")
                        key_tuple = tuple(_coerce_state(p) for p in parts)
                    cpt[key_tuple] = {_coerce_state(sk): float(sv) for sk, sv in dist.items()}
            nodes[name] = CausalNode(
                name=name,
                parents=parents,
                weights=weights,
                intercept=intercept,
                noise_mean=noise_mean,
                states=states,
                cpt=cpt,
            )
        scm = cls(nodes=nodes)
        _ = scm.topo_order(use_rust=False)
        return scm

    def to_dict(self) -> dict[str, Any]:
        """Serialize SCM to a JSON-compatible dictionary."""
        return {"nodes": {k: self.nodes[k].to_dict() for k in sorted(self.nodes)}}


def _coerce_state(raw: Any) -> Any:
    if isinstance(raw, (int, float, bool)):
        return raw
    s = str(raw)
    if s in {"0", "1"}:
        return int(s)
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


@dataclass(frozen=True)
class SurgeryTrace:
    """Result of do(X=x) graph surgery and interventional propagation."""

    interventions: dict[str, float]
    removed_edges: list[tuple[str, str]]
    surviving_edges: list[tuple[str, str]]
    topo_order: list[str]
    dag_hash: str
    interventional_expectations: dict[str, float]
    interventional_distribution: dict[Any, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert trace to a JSON-serializable dictionary."""
        out: dict[str, Any] = {
            "interventions": dict(self.interventions),
            "removed_edges": [list(e) for e in self.removed_edges],
            "surviving_edges": [list(e) for e in self.surviving_edges],
            "topo_order": list(self.topo_order),
            "dag_hash": self.dag_hash,
            "interventional_expectations": dict(self.interventional_expectations),
        }
        if self.interventional_distribution is not None:
            out["interventional_distribution"] = {
                str(k): v for k, v in self.interventional_distribution.items()
            }
        return out


def _discrete_interventional_distribution(
    scm: StructuralCausalModel,
    order: list[str],
    interventions: dict[str, Any],
    target: str,
) -> tuple[dict[str, float], dict[Any, float]]:
    """Compute exact marginal interventional distribution P(target | do(X=x)) via enumeration."""
    state_spaces: list[tuple[Any, ...]] = []
    for n in order:
        if n in interventions:
            state_spaces.append((interventions[n],))
        else:
            node = scm.nodes[n]
            if not node.states:
                raise ValueError(f"node '{n}' missing states for discrete CPT enumeration")
            state_spaces.append(node.states)

    target_dist: dict[Any, float] = {}
    expectations: dict[str, float] = {n: 0.0 for n in order}
    total_prob = 0.0

    for assignment in itertools.product(*state_spaces):
        env = dict(zip(order, assignment))
        prob = 1.0
        for n in order:
            if n in interventions:
                continue
            node = scm.nodes[n]
            if node.cpt is None:
                raise ValueError(f"node '{n}' missing CPT")
            pa_key = tuple(env[p] for p in node.parents)
            row = node.cpt.get(pa_key)
            if row is None:
                raise ValueError(f"missing CPT entry for node '{n}' with parents {pa_key}")
            p_val = float(row.get(env[n], 0.0))
            if p_val == 0.0:
                prob = 0.0
                break
            prob *= p_val
        if prob <= 0.0:
            continue
        total_prob += prob
        t_val = env[target]
        target_dist[t_val] = target_dist.get(t_val, 0.0) + prob
        for n in order:
            val = env[n]
            if isinstance(val, (int, float, bool)):
                expectations[n] += prob * float(val)

    if total_prob > 0.0:
        for k in list(target_dist):
            target_dist[k] /= total_prob
        for n in expectations:
            expectations[n] /= total_prob

    return expectations, target_dist


def do_surgery(
    scm: StructuralCausalModel,
    interventions: dict[str, float],
    target: str | None = None,
    *,
    use_rust: bool = True,
) -> SurgeryTrace:
    """Perform Pearl do(X=x) graph surgery and compute interventional expectations."""
    for k in interventions:
        if k not in scm.nodes:
            raise ValueError(f"intervened node '{k}' not found in SCM")
    if target is not None and target not in scm.nodes:
        raise ValueError(f"target node '{target}' not found in SCM")

    all_edges = scm.edges
    intervened_names = sorted(interventions.keys())
    surviving, order, d_hash = rust_graph_surgery(
        scm.node_names, all_edges, intervened_names, use_rust=use_rust
    )
    surviving_set = set(surviving)
    removed = sorted(e for e in all_edges if e not in surviving_set)

    has_cpts = all((n in interventions) or (scm.nodes[n].cpt is not None) for n in order)
    dist: dict[Any, float] | None = None
    if has_cpts and target is not None:
        expectations, dist = _discrete_interventional_distribution(
            scm, order, interventions, target
        )
    else:
        expectations = {}
        for n in order:
            if n in interventions:
                expectations[n] = float(interventions[n])
            else:
                node = scm.nodes[n]
                pa_vals = {p: expectations[p] for p in node.parents}
                expectations[n] = node.evaluate(pa_vals)

    return SurgeryTrace(
        interventions={k: float(v) for k, v in interventions.items()},
        removed_edges=removed,
        surviving_edges=surviving,
        topo_order=order,
        dag_hash=d_hash,
        interventional_expectations=expectations,
        interventional_distribution=dist,
    )


def average_causal_effect(
    scm: StructuralCausalModel,
    treatment: str,
    outcome: str,
    x1: float = 1.0,
    x0: float = 0.0,
    *,
    use_rust: bool = True,
) -> dict[str, Any]:
    """Compute ACE = E[Y | do(X=x1)] - E[Y | do(X=x0)] via graph surgery."""
    t1 = do_surgery(scm, {treatment: x1}, target=outcome, use_rust=use_rust)
    t0 = do_surgery(scm, {treatment: x0}, target=outcome, use_rust=use_rust)
    e_y1 = t1.interventional_expectations[outcome]
    e_y0 = t0.interventional_expectations[outcome]
    return {
        "treatment": treatment,
        "outcome": outcome,
        "x1": float(x1),
        "x0": float(x0),
        "e_y_do_x1": e_y1,
        "e_y_do_x0": e_y0,
        "ace": e_y1 - e_y0,
        "dag_hash_x1": t1.dag_hash,
        "dag_hash_x0": t0.dag_hash,
    }
