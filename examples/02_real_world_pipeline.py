#!/usr/bin/env python3
"""Real-world incident attribution pipeline for causal-do."""
from __future__ import annotations

from causal_do import (
    CausalNode,
    StructuralCausalModel,
    average_causal_effect,
    do_surgery,
    find_minimal_backdoor_set,
    shapley_fault_attribution,
)


def main() -> None:
    scm = StructuralCausalModel(
        nodes={
            "traffic": CausalNode(name="traffic", intercept=100.0),
            "pool_exhausted": CausalNode(
                name="pool_exhausted", parents=("traffic",), weights={"traffic": 0.01}
            ),
            "p99_ms": CausalNode(
                name="p99_ms",
                parents=("traffic", "pool_exhausted"),
                weights={"traffic": 0.2, "pool_exhausted": 40.0},
            ),
        }
    )
    backdoor = find_minimal_backdoor_set(scm.node_names, scm.edges, "pool_exhausted", "p99_ms")
    ace = average_causal_effect(scm, "pool_exhausted", "p99_ms", x1=1.0, x0=0.0)
    trace = do_surgery(scm, {"pool_exhausted": 0.0}, target="p99_ms")
    shapley = shapley_fault_attribution(
        scm,
        {"traffic": 200.0, "pool_exhausted": 1.0, "p99_ms": 80.0},
        {"traffic": 100.0, "pool_exhausted": 0.0, "p99_ms": 20.0},
        "p99_ms",
    )
    print("Backdoor set:", backdoor, "ACE:", ace["ace"], "Post-surgery p99:", trace.interventional_expectations["p99_ms"])
    print("Shapley top cause:", shapley["top_cause"])


if __name__ == "__main__":
    main()
