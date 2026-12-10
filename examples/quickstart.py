"""Quickstart example demonstrating all four causal-do engines."""

from __future__ import annotations

from causal_do import (
    CausalNode,
    StructuralCausalModel,
    average_causal_effect,
    counterfactual_replay,
    do_surgery,
    find_minimal_backdoor_set,
    shapley_fault_attribution,
)


def main() -> None:
    scm = StructuralCausalModel(
        nodes={
            "load": CausalNode(name="load", intercept=1.0),
            "cache_miss": CausalNode(
                name="cache_miss", parents=("load",), weights={"load": 0.5}
            ),
            "latency_ms": CausalNode(
                name="latency_ms",
                parents=("load", "cache_miss"),
                weights={"load": 10.0, "cache_miss": 80.0},
                intercept=20.0,
            ),
        }
    )

    trace = do_surgery(scm, {"cache_miss": 0.0}, target="latency_ms")
    ace = average_causal_effect(scm, "cache_miss", "latency_ms", x1=1.0, x0=0.0)
    adj = find_minimal_backdoor_set(scm.node_names, scm.edges, "cache_miss", "latency_ms")

    incident = {"load": 3.0, "cache_miss": 2.5, "latency_ms": 270.0}
    baseline = {"load": 1.0, "cache_miss": 0.5, "latency_ms": 70.0}
    cf = counterfactual_replay(scm, incident, {"cache_miss": 0.5}, "latency_ms")
    shapley = shapley_fault_attribution(scm, incident, baseline, "latency_ms")

    print("Interventional latency (do(cache_miss=0)):", trace.interventional_expectations["latency_ms"])
    print("ACE(cache_miss -> latency_ms):", ace["ace"])
    print("Minimal backdoor set:", adj)
    print("Counterfactual latency (had cache_miss=0.5):", cf.counterfactual_outcome)
    print("Shapley top cause:", shapley["top_cause"], shapley["attributions"])


if __name__ == "__main__":
    main()
