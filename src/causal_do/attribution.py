"""BWI-315 (Shapley-Fault): Interventional Shapley fault attribution and PN/PS."""

from __future__ import annotations

import itertools
import math
from typing import Any

from .surgery import StructuralCausalModel, do_surgery


def shapley_fault_attribution(
    scm: StructuralCausalModel,
    observed: dict[str, float],
    baseline: dict[str, float],
    target: str,
    candidates: list[str] | None = None,
    *,
    use_rust: bool = True,
) -> dict[str, Any]:
    """Compute exact interventional Shapley fault attributions for an incident."""
    if target not in scm.nodes:
        raise ValueError(f"target node '{target}' not found in SCM")

    if candidates is None:
        players = sorted(
            n
            for n in scm.node_names
            if n != target and n in observed and n in baseline and observed[n] != baseline[n]
        )
    else:
        for c in candidates:
            if c not in scm.nodes:
                raise ValueError(f"candidate node '{c}' not found in SCM")
            if c not in observed or c not in baseline:
                raise ValueError(f"candidate '{c}' must be present in both observed and baseline")
        players = sorted(set(candidates))

    n_players = len(players)
    if n_players == 0:
        base_trace = do_surgery(scm, {}, target=target, use_rust=use_rust)
        val = base_trace.interventional_expectations[target]
        return {
            "target": target,
            "candidates": [],
            "attributions": {},
            "normalized_shares": {},
            "baseline_outcome": val,
            "observed_outcome": val,
            "total_delta": 0.0,
            "top_cause": None,
        }

    cache: dict[tuple[str, ...], float] = {}

    def value_fn(subset: tuple[str, ...]) -> float:
        if subset in cache:
            return cache[subset]
        s_set = set(subset)
        interventions = {
            p: float(observed[p]) if p in s_set else float(baseline[p]) for p in players
        }
        trace = do_surgery(scm, interventions, target=target, use_rust=use_rust)
        out = float(trace.interventional_expectations[target])
        cache[subset] = out
        return out

    phi: dict[str, float] = {p: 0.0 for p in players}
    n_fact = math.factorial(n_players)

    for i, player in enumerate(players):
        others = [p for j, p in enumerate(players) if j != i]
        for r in range(len(others) + 1):
            weight = (math.factorial(r) * math.factorial(n_players - r - 1)) / n_fact
            for comb in itertools.combinations(others, r):
                s_key = tuple(sorted(comb))
                s_with_i = tuple(sorted((*comb, player)))
                phi[player] += weight * (value_fn(s_with_i) - value_fn(s_key))

    v_empty = value_fn(())
    v_full = value_fn(tuple(players))
    total_delta = v_full - v_empty

    sorted_items = sorted(phi.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
    attributions = {k: v for k, v in sorted_items}
    if abs(total_delta) > 1e-12:
        shares = {k: v / total_delta for k, v in sorted_items}
    else:
        shares = {k: 0.0 for k, _ in sorted_items}

    return {
        "target": target,
        "candidates": players,
        "attributions": attributions,
        "normalized_shares": shares,
        "baseline_outcome": v_empty,
        "observed_outcome": v_full,
        "total_delta": total_delta,
        "top_cause": sorted_items[0][0],
    }


def compute_pn_ps(
    scm: StructuralCausalModel,
    treatment: str,
    outcome: str,
    noise_samples: list[dict[str, float]],
    x_fault: float = 1.0,
    x_clean: float = 0.0,
    y_fail: float = 1.0,
    *,
    tol: float = 1e-9,
    use_rust: bool = True,
) -> dict[str, Any]:
    """Compute Pearl's Probability of Necessity (PN), Sufficiency (PS), and PNS."""
    if not noise_samples:
        raise ValueError("noise_samples must be non-empty")

    order = scm.topo_order(use_rust=use_rust)
    xy_11 = 0
    pn_hits = 0
    xy_00 = 0
    ps_hits = 0
    pns_hits = 0

    def _eval_with_do(
        u: dict[str, float], forced: dict[str, float] | None = None
    ) -> dict[str, float]:
        env: dict[str, float] = {}
        for n in order:
            if forced is not None and n in forced:
                env[n] = forced[n]
            else:
                node = scm.nodes[n]
                pa_vals = {p: env[p] for p in node.parents}
                env[n] = node.evaluate(pa_vals, noise=float(u.get(n, node.noise_mean)))
        return env

    for u in noise_samples:
        factual = _eval_with_do(u)
        x_obs = factual[treatment]
        y_obs = factual[outcome]
        is_x_fault = abs(x_obs - x_fault) <= tol
        is_x_clean = abs(x_obs - x_clean) <= tol
        is_y_fail = abs(y_obs - y_fail) <= tol

        cf_clean = _eval_with_do(u, {treatment: x_clean})[outcome]
        cf_fault = _eval_with_do(u, {treatment: x_fault})[outcome]

        clean_avoids_fail = abs(cf_clean - y_fail) > tol
        fault_causes_fail = abs(cf_fault - y_fail) <= tol

        if is_x_fault and is_y_fail:
            xy_11 += 1
            if clean_avoids_fail:
                pn_hits += 1
        if is_x_clean and not is_y_fail:
            xy_00 += 1
            if fault_causes_fail:
                ps_hits += 1
        if fault_causes_fail and clean_avoids_fail:
            pns_hits += 1

    pn = (pn_hits / xy_11) if xy_11 > 0 else None
    ps = (ps_hits / xy_00) if xy_00 > 0 else None
    pns = pns_hits / len(noise_samples)
    return {
        "treatment": treatment,
        "outcome": outcome,
        "samples": len(noise_samples),
        "xy_11_count": xy_11,
        "xy_00_count": xy_00,
        "pn": pn,
        "ps": ps,
        "pns": pns,
    }
