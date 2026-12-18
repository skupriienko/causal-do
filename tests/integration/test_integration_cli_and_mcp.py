"""Integration tests for causal-do CLI and JSON-RPC 2.0 MCP server."""

from __future__ import annotations

import json

from causal_do.cli import main as cli_main
from causal_do.mcp_server import handle_jsonrpc_request
from causal_do.mcp_server import main as mcp_main

_SCM_JSON = json.dumps(
    {
        "nodes": {
            "Z": {"parents": [], "intercept": 1.0},
            "X": {"parents": ["Z"], "weights": {"Z": 1.0}},
            "Y": {"parents": ["X", "Z"], "weights": {"X": 2.0, "Z": 0.5}},
        }
    }
)


def test_cli_lineage_and_doctor(capsys) -> None:
    rc = cli_main(["--json", "lineage"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["prototype"] == "PROTO-V49-01"

    rc2 = cli_main(["--json", "doctor"])
    assert rc2 == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["package"] == "causal-do"
    assert doc["rust_worker_healthy"] is True


def test_cli_four_subcommands(capsys) -> None:
    assert (
        cli_main(["--json", "surgery", "--scm", _SCM_JSON, "--do", '{"X": 3}', "--target", "Y"])
        == 0
    )
    s_out = json.loads(capsys.readouterr().out)
    assert s_out["interventional_expectations"]["Y"] == 6.5

    obs = json.dumps({"Z": 2.0, "X": 2.0, "Y": 5.0})
    assert (
        cli_main(
            [
                "--json",
                "counterfactual",
                "--scm",
                _SCM_JSON,
                "--observed",
                obs,
                "--do",
                '{"X": 0}',
                "--target",
                "Y",
            ]
        )
        == 0
    )
    cf_out = json.loads(capsys.readouterr().out)
    assert cf_out["counterfactual_outcome"] == 1.0

    assert (
        cli_main(["--json", "backdoor", "--scm", _SCM_JSON, "--treatment", "X", "--outcome", "Y"])
        == 0
    )
    bd_out = json.loads(capsys.readouterr().out)
    assert bd_out["minimal_adjustment_set"] == ["Z"]

    base = json.dumps({"Z": 0.0, "X": 0.0, "Y": 0.0})
    assert (
        cli_main(
            [
                "--json",
                "attribute",
                "--scm",
                _SCM_JSON,
                "--observed",
                obs,
                "--baseline",
                base,
                "--target",
                "Y",
            ]
        )
        == 0
    )
    attr_out = json.loads(capsys.readouterr().out)
    assert attr_out["top_cause"] == "X"


def test_mcp_server_selftest_and_dispatch(capsys) -> None:
    assert mcp_main(["--self-test"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["self_test_ok"] is True
    assert st["tools"] == 5

    err_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        }
    )
    assert err_resp["result"]["isError"] is True
