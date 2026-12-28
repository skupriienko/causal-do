"""Unit tests for causal-do core algorithms and Rust/Python parity."""

from __future__ import annotations

import math

import pytest

from causal_do import (
    CAPABILITY_LINEAGE,
    CausalNode,
    StructuralCausalModel,
    average_causal_effect,
    backdoor_adjust,
    compute_pn_ps,
    counterfactual_replay,
    do_surgery,
    find_minimal_backdoor_set,
    is_d_separated,
    satisfies_backdoor,
    shapley_fault_attribution,
)
from causal_do.rust_core import (
    dag_hash_py,
    find_worker_binary,
    is_d_separated_py,
    rust_graph_surgery,
    topo_sort_py,
)


def _confounded_scm() -> StructuralCausalModel:
    return StructuralCausalModel(
        nodes={
            "Z": CausalNode(name="Z", parents=(), intercept=2.0),
            "X": CausalNode(name="X", parents=("Z",), weights={"Z": 1.5}, intercept=0.0),
            "Y": CausalNode(
                name="Y", parents=("X", "Z"), weights={"X": 3.0, "Z": 2.0}, intercept=1.0
            ),
        }
    )


def test_capability_lineage_metadata() -> None:
    assert CAPABILITY_LINEAGE["prototype"] == "PROTO-V49-01"
    ideas = CAPABILITY_LINEAGE["ideas"]
    assert isinstance(ideas, dict)
    assert set(ideas.keys()) == {"CAP-312", "CAP-313", "CAP-314", "CAP-315"}


def test_rust_python_parity_surgery_and_dsep() -> None:
    assert find_worker_binary() is not None
    nodes = ["Z", "X", "Y"]
    edges = [("Z", "X"), ("Z", "Y"), ("X", "Y")]

    r_edges, r_order, r_hash = rust_graph_surgery(nodes, edges, ["X"], use_rust=True)
    p_edges, p_order, p_hash = rust_graph_surgery(nodes, edges, ["X"], use_rust=False)
    assert r_edges == p_edges == [("X", "Y"), ("Z", "Y")]
    assert r_order == p_order
    assert r_hash == p_hash == dag_hash_py(nodes, p_edges)

    assert topo_sort_py(nodes, edges) == ["Z", "X", "Y"]
    assert is_d_separated(nodes, edges, "X", "Y", ["Z"], use_rust=True) is False
    assert is_d_separated_py(nodes, edges, "X", "Y", ["Z"]) is False


def test_surgery_and_ace_linear() -> None:
    scm = _confounded_scm()
    trace = do_surgery(scm, {"X": 4.0}, target="Y")
    assert trace.removed_edges == [("Z", "X")]
    assert trace.interventional_expectations["Z"] == pytest.approx(2.0)
    assert trace.interventional_expectations["X"] == pytest.approx(4.0)
    # Y = 1 + 3*4 + 2*2 = 17
    assert trace.interventional_expectations["Y"] == pytest.approx(17.0)

    ace = average_causal_effect(scm, "X", "Y", x1=2.0, x0=0.0)
    assert ace["ace"] == pytest.approx(6.0)


def test_surgery_discrete_cpt() -> None:
    scm = StructuralCausalModel(
        nodes={
            "Z": CausalNode(name="Z", states=(0, 1), cpt={(): {0: 0.5, 1: 0.5}}),
            "X": CausalNode(
                name="X",
                parents=("Z",),
                states=(0, 1),
                cpt={(0,): {0: 0.9, 1: 0.1}, (1,): {0: 0.1, 1: 0.9}},
            ),
            "Y": CausalNode(
                name="Y",
                parents=("X", "Z"),
                states=(0, 1),
                cpt={
                    (0, 0): {0: 0.8, 1: 0.2},
                    (0, 1): {0: 0.6, 1: 0.4},
                    (1, 0): {0: 0.2, 1: 0.8},
                    (1, 1): {0: 0.1, 1: 0.9},
                },
            ),
        }
    )
    trace = do_surgery(scm, {"X": 1}, target="Y")
    assert trace.interventional_distribution is not None
    # P(Y=1 | do(X=1)) = 0.5*0.8 + 0.5*0.9 = 0.85
    assert trace.interventional_distribution[1] == pytest.approx(0.85)
    assert trace.interventional_distribution[0] == pytest.approx(0.15)


def test_counterfactual_abduction_action_prediction() -> None:
    scm = _confounded_scm()
    # Observed incident: Z=3, X=5 (u_X = 5 - 1.5*3 = 0.5), Y=25 (u_Y = 25 - (1 + 3*5 + 2*3) = 3.0)
    obs = {"Z": 3.0, "X": 5.0, "Y": 25.0}
    cf = counterfactual_replay(scm, obs, {"X": 1.0}, "Y")
    assert cf.abducted_noise["Z"] == pytest.approx(1.0)
    assert cf.abducted_noise["X"] == pytest.approx(0.5)
    assert cf.abducted_noise["Y"] == pytest.approx(3.0)
    # Counterfactual Y = 1 + 3*1 + 2*3 + 3.0 = 13.0
    assert cf.counterfactual_outcome == pytest.approx(13.0)
    assert cf.delta == pytest.approx(-12.0)


def test_d_separation_and_backdoor_solver() -> None:
    nodes = ["Z", "X", "M", "Y", "C"]
    edges = [
        ("Z", "X"),
        ("Z", "Y"),
        ("X", "M"),
        ("M", "Y"),
        ("X", "C"),
        ("Y", "C"),  # C is a collider (descendant of X and Y)
    ]
    assert is_d_separated(nodes, edges, "X", "Y", []) is False
    assert satisfies_backdoor(nodes, edges, "X", "Y", []) is False
    assert satisfies_backdoor(nodes, edges, "X", "Y", ["M"]) is False  # descendant of X
    assert satisfies_backdoor(nodes, edges, "X", "Y", ["C"]) is False  # collider descendant
    assert satisfies_backdoor(nodes, edges, "X", "Y", ["Z"]) is True
    assert find_minimal_backdoor_set(nodes, edges, "X", "Y") == ["Z"]


def test_simpson_paradox_detection() -> None:
    # Classic Simpson's Paradox:
    # Z=0 (mild): X=1 has 90% success, X=0 has 80% success (+0.10)
    # Z=1 (severe): X=1 has 50% success, X=0 has 40% success (+0.10)
    # Most X=1 are severe (Z=1), most X=0 are mild (Z=0) -> naive effect is negative!
    records: list[dict[str, int]] = []
    records.extend([{"Z": 0, "X": 1, "Y": 1}] * 9 + [{"Z": 0, "X": 1, "Y": 0}] * 1)
    records.extend([{"Z": 0, "X": 0, "Y": 1}] * 32 + [{"Z": 0, "X": 0, "Y": 0}] * 8)
    records.extend([{"Z": 1, "X": 1, "Y": 1}] * 20 + [{"Z": 1, "X": 1, "Y": 0}] * 20)
    records.extend([{"Z": 1, "X": 0, "Y": 1}] * 4 + [{"Z": 1, "X": 0, "Y": 0}] * 6)

    res = backdoor_adjust(records, "X", "Y", ["Z"])
    assert res["naive_effect"] < 0.0
    assert res["adjusted_effect"] == pytest.approx(0.10)
    assert res["simpson_paradox_detected"] is True


def test_shapley_fault_attribution_and_pn_ps() -> None:
    scm = StructuralCausalModel(
        nodes={
            "A": CausalNode(name="A"),
            "B": CausalNode(name="B"),
            "Y": CausalNode(name="Y", parents=("A", "B"), weights={"A": 2.0, "B": 5.0}),
        }
    )
    res = shapley_fault_attribution(
        scm,
        observed={"A": 1.0, "B": 1.0, "Y": 7.0},
        baseline={"A": 0.0, "B": 0.0, "Y": 0.0},
        target="Y",
    )
    assert res["top_cause"] == "B"
    assert res["attributions"]["A"] == pytest.approx(2.0)
    assert res["attributions"]["B"] == pytest.approx(5.0)
    assert math.isclose(sum(res["attributions"].values()), res["total_delta"], rel_tol=1e-9)

    # Binary OR-like fault model: Y = 1 if (X >= 1 or U_Y >= 1) else 0
    or_scm = StructuralCausalModel(
        nodes={
            "X": CausalNode(name="X"),
            "Y": CausalNode(
                name="Y",
                parents=("X",),
                equation=lambda pa, u: 1.0 if (pa["X"] >= 1.0 or u >= 1.0) else 0.0,
            ),
        }
    )
    samples = [
        {"X": 1.0, "Y": 0.0},  # X caused Y; without X, Y=0 (necessary)
        {"X": 1.0, "Y": 1.0},  # overdetermined; without X, Y=1 (not necessary)
        {"X": 0.0, "Y": 0.0},  # healthy; with X, Y=1 (sufficient)
    ]
    pn_ps = compute_pn_ps(or_scm, "X", "Y", samples)
    assert pn_ps["pn"] == pytest.approx(0.5)
    assert pn_ps["ps"] == pytest.approx(1.0)
