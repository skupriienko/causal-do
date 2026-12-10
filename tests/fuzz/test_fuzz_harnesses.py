"""Fuzz and negative-input boundary harnesses for causal-do."""

from __future__ import annotations

import pytest

from causal_do import CausalNode, StructuralCausalModel, backdoor_adjust, do_surgery
from causal_do.mcp_server import handle_jsonrpc_request
from causal_do.rust_core import is_d_separated, topo_sort


def test_fuzz_rejects_cycles_and_self_loops() -> None:
    with pytest.raises(ValueError, match="cycle"):
        topo_sort(["A", "B"], [("A", "B"), ("B", "A")], use_rust=True)
    with pytest.raises(ValueError, match="self-loop"):
        topo_sort(["A"], [("A", "A")], use_rust=False)


def test_fuzz_rejects_unknown_nodes_and_empty_records() -> None:
    scm = StructuralCausalModel(nodes={"X": CausalNode(name="X")})
    with pytest.raises(ValueError, match="not found"):
        do_surgery(scm, {"UNKNOWN": 1.0})
    with pytest.raises(ValueError, match="unknown node"):
        is_d_separated(["X"], [], "X", "MISSING", [], use_rust=True)
    with pytest.raises(ValueError, match="non-empty"):
        backdoor_adjust([], "X", "Y", [])


def test_fuzz_mcp_unknown_method() -> None:
    resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "invalid/method"})
    assert "error" in resp
    assert resp["error"]["code"] == -32601
