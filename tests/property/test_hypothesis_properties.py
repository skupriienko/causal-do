"""Property-based tests using Hypothesis for causal-do invariants."""

from __future__ import annotations

import math

from hypothesis import given, settings
from hypothesis import strategies as st

from causal_do import (
    CausalNode,
    StructuralCausalModel,
    counterfactual_replay,
    shapley_fault_attribution,
)
from causal_do.rust_core import is_d_separated, rust_graph_surgery


@given(
    w_a=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    w_b=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    a_obs=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    b_obs=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=30)
def test_shapley_efficiency_axiom_property(
    w_a: float, w_b: float, a_obs: float, b_obs: float
) -> None:
    scm = StructuralCausalModel(
        nodes={
            "A": CausalNode(name="A"),
            "B": CausalNode(name="B"),
            "Y": CausalNode(name="Y", parents=("A", "B"), weights={"A": w_a, "B": w_b}),
        }
    )
    res = shapley_fault_attribution(
        scm,
        observed={"A": a_obs, "B": b_obs, "Y": w_a * a_obs + w_b * b_obs},
        baseline={"A": 0.0, "B": 0.0, "Y": 0.0},
        target="Y",
        candidates=["A", "B"],
        use_rust=False,
    )
    assert math.isclose(
        sum(res["attributions"].values()), res["total_delta"], abs_tol=1e-7, rel_tol=1e-7
    )


@given(
    x_obs=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    y_obs=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=25)
def test_counterfactual_consistency_axiom(x_obs: float, y_obs: float) -> None:
    """Intervening with the already-observed value must yield zero delta (Consistency)."""
    scm = StructuralCausalModel(
        nodes={
            "X": CausalNode(name="X"),
            "Y": CausalNode(name="Y", parents=("X",), weights={"X": 2.0}, intercept=1.0),
        }
    )
    cf = counterfactual_replay(
        scm,
        observed={"X": x_obs, "Y": y_obs},
        intervention={"X": x_obs},
        target="Y",
        use_rust=False,
    )
    assert math.isclose(cf.delta, 0.0, abs_tol=1e-9)


@given(mask=st.integers(min_value=0, max_value=15))
@settings(max_examples=16)
def test_rust_python_d_sep_and_surgery_parity_property(mask: int) -> None:
    nodes = ["A", "B", "C", "D"]
    all_possible = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]
    edges = [e for idx, e in enumerate(all_possible) if (mask >> idx) & 1]

    r_surg = rust_graph_surgery(nodes, edges, ["B"], use_rust=True)
    p_surg = rust_graph_surgery(nodes, edges, ["B"], use_rust=False)
    assert r_surg == p_surg

    assert is_d_separated(nodes, edges, "A", "D", ["B", "C"], use_rust=True) == is_d_separated(
        nodes, edges, "A", "D", ["B", "C"], use_rust=False
    )
