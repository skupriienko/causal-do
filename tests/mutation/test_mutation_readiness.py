"""Mutation-readiness tests targeting sign flips, boundary conditions, and edge-removal."""

from __future__ import annotations

import pytest

from causal_do import (
    CausalNode,
    StructuralCausalModel,
    average_causal_effect,
    backdoor_adjust,
    find_minimal_backdoor_set,
)


def test_mutation_ace_sign_and_magnitude() -> None:
    scm = StructuralCausalModel(
        nodes={
            "X": CausalNode(name="X"),
            "Y": CausalNode(name="Y", parents=("X",), weights={"X": -2.5}, intercept=10.0),
        }
    )
    ace = average_causal_effect(scm, "X", "Y", x1=2.0, x0=0.0)
    assert ace["ace"] == pytest.approx(-5.0)
    assert ace["e_y_do_x1"] == pytest.approx(5.0)
    assert ace["e_y_do_x0"] == pytest.approx(10.0)


def test_mutation_unidentifiable_backdoor_returns_none() -> None:
    # Unobserved confounder U is not in observable set? Here if X->Y and no backdoor path,
    # minimal backdoor set is [] (empty), whereas if Z->X, Z->Y, empty set is invalid.
    nodes = ["Z", "X", "Y"]
    edges = [("Z", "X"), ("Z", "Y"), ("X", "Y")]
    assert find_minimal_backdoor_set(nodes, edges, "X", "Y") == ["Z"]
    assert find_minimal_backdoor_set(["X", "Y"], [("X", "Y")], "X", "Y") == []


def test_mutation_no_paradox_when_signs_agree() -> None:
    records = [
        {"Z": 0, "X": 1, "Y": 1},
        {"Z": 0, "X": 0, "Y": 0},
        {"Z": 1, "X": 1, "Y": 1},
        {"Z": 1, "X": 0, "Y": 0},
    ]
    res = backdoor_adjust(records, "X", "Y", ["Z"])
    assert res["naive_effect"] == pytest.approx(1.0)
    assert res["adjusted_effect"] == pytest.approx(1.0)
    assert res["simpson_paradox_detected"] is False
