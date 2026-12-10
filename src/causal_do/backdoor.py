"""BWI-314 (Simpson-Shield): d-separation, minimal backdoor adjustment, and Simpson's Paradox shield."""

from __future__ import annotations

import itertools
from collections import deque
from typing import Any

from .rust_core import is_d_separated as _rust_d_sep
from .rust_core import topo_sort


def is_d_separated(
    nodes: list[str],
    edges: list[tuple[str, str]],
    x: str,
    y: str,
    z: list[str],
    *,
    use_rust: bool = True,
) -> bool:
    """Test whether x and y are d-separated given conditioning set z."""
    return _rust_d_sep(nodes, edges, x, y, z, use_rust=use_rust)


def _descendants(nodes: list[str], edges: list[tuple[str, str]], source: str) -> set[str]:
    children: dict[str, list[str]] = {n: [] for n in nodes}
    for u, v in edges:
        children.setdefault(u, []).append(v)
    desc: set[str] = set()
    q: deque[str] = deque(children.get(source, ()))
    while q:
        cur = q.popleft()
        if cur not in desc:
            desc.add(cur)
            for nxt in children.get(cur, ()):
                if nxt not in desc:
                    q.append(nxt)
    return desc


def satisfies_backdoor(
    nodes: list[str],
    edges: list[tuple[str, str]],
    treatment: str,
    outcome: str,
    adjustment_set: list[str],
    *,
    use_rust: bool = True,
) -> bool:
    """Check Pearl's Backdoor Criterion for (treatment, outcome, adjustment_set)."""
    all_nodes = sorted(set(nodes) | {u for u, _ in edges} | {v for _, v in edges})
    topo_sort(all_nodes, edges, use_rust=use_rust)
    if treatment not in all_nodes or outcome not in all_nodes:
        raise ValueError("treatment and outcome must be nodes in the graph")
    if treatment == outcome:
        return False

    adj_set = set(adjustment_set)
    if treatment in adj_set or outcome in adj_set:
        return False
    if not adj_set.issubset(set(all_nodes)):
        return False

    # Condition 1: No node in Z is a descendant of treatment.
    desc = _descendants(all_nodes, edges, treatment)
    if adj_set & desc:
        return False

    # Condition 2: Z d-separates treatment and outcome in G_{\underline{X}}
    # (graph with all outgoing edges from treatment removed).
    edges_no_out = [(u, v) for u, v in edges if u != treatment]
    return is_d_separated(
        all_nodes, edges_no_out, treatment, outcome, sorted(adj_set), use_rust=use_rust
    )


def find_minimal_backdoor_set(
    nodes: list[str],
    edges: list[tuple[str, str]],
    treatment: str,
    outcome: str,
    *,
    use_rust: bool = True,
) -> list[str] | None:
    """Find a minimum-cardinality backdoor adjustment set, or None if unidentifiable."""
    all_nodes = sorted(set(nodes) | {u for u, _ in edges} | {v for _, v in edges})
    topo_sort(all_nodes, edges, use_rust=use_rust)
    desc = _descendants(all_nodes, edges, treatment)
    candidates = [
        n for n in all_nodes if n != treatment and n != outcome and n not in desc
    ]
    for size in range(len(candidates) + 1):
        for subset in itertools.combinations(candidates, size):
            cand = list(subset)
            if satisfies_backdoor(
                all_nodes, edges, treatment, outcome, cand, use_rust=use_rust
            ):
                return cand
    return None


def backdoor_adjust(
    records: list[dict[str, Any]],
    treatment: str,
    outcome: str,
    adjustment_set: list[str],
) -> dict[str, Any]:
    """Compute naive vs backdoor-adjusted causal effect and detect Simpson's Paradox."""
    if not records:
        raise ValueError("records must be non-empty")

    x1_vals = [float(r[outcome]) for r in records if int(r[treatment]) == 1]
    x0_vals = [float(r[outcome]) for r in records if int(r[treatment]) == 0]
    if not x1_vals or not x0_vals:
        raise ValueError("records must contain both treatment=1 and treatment=0 samples")

    naive_e1 = sum(x1_vals) / len(x1_vals)
    naive_e0 = sum(x0_vals) / len(x0_vals)
    naive_effect = naive_e1 - naive_e0

    if not adjustment_set:
        return {
            "treatment": treatment,
            "outcome": outcome,
            "adjustment_set": [],
            "naive_effect": naive_effect,
            "adjusted_effect": naive_effect,
            "simpson_paradox_detected": False,
            "strata_count": 1,
        }

    strata: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for rec in records:
        key = tuple(rec[z] for z in adjustment_set)
        strata.setdefault(key, []).append(rec)

    total_n = len(records)
    adjusted_effect = 0.0
    valid_weight = 0.0
    for group in strata.values():
        g1 = [float(r[outcome]) for r in group if int(r[treatment]) == 1]
        g0 = [float(r[outcome]) for r in group if int(r[treatment]) == 0]
        if not g1 or not g0:
            continue
        p_z = len(group) / total_n
        diff_z = (sum(g1) / len(g1)) - (sum(g0) / len(g0))
        adjusted_effect += p_z * diff_z
        valid_weight += p_z

    if valid_weight > 0.0 and valid_weight < 1.0:
        adjusted_effect /= valid_weight

    paradox = (naive_effect > 1e-12 and adjusted_effect < -1e-12) or (
        naive_effect < -1e-12 and adjusted_effect > 1e-12
    )
    return {
        "treatment": treatment,
        "outcome": outcome,
        "adjustment_set": list(adjustment_set),
        "naive_effect": naive_effect,
        "adjusted_effect": adjusted_effect,
        "simpson_paradox_detected": paradox,
        "strata_count": len(strata),
    }
