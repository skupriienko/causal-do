"""Zero-dependency Stdio JSON-RPC 2.0 MCP server for causal-do."""

from __future__ import annotations

import json
import sys
from typing import Any

from . import CAPABILITY_LINEAGE, __version__
from .attribution import shapley_fault_attribution
from .backdoor import backdoor_adjust, find_minimal_backdoor_set, is_d_separated
from .counterfactual import counterfactual_replay
from .surgery import StructuralCausalModel, average_causal_effect, do_surgery

MAX_MCP_CHARS = 8000

MCP_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "causal_surgery",
        "description": "Perform Pearl do(X=x) graph surgery and compute interventional expectations and ACE.",
    },
    {
        "name": "causal_counterfactual",
        "description": "Run 3-step Pearl Abduction-Action-Prediction counterfactual incident replay.",
    },
    {
        "name": "causal_backdoor",
        "description": "Solve minimal backdoor adjustment set, test d-separation, and detect Simpson's Paradox.",
    },
    {
        "name": "causal_attribute",
        "description": "Compute exact interventional Shapley fault attributions for an incident trace.",
    },
    {
        "name": "causal_lineage",
        "description": "Return CAP-312..315 -> PROTO-V49-01 lineage metadata.",
    },
)


def _bound_output(payload: Any) -> str:
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if len(text) <= MAX_MCP_CHARS:
        return text
    return text[: MAX_MCP_CHARS - 20] + "\n... [TRUNCATED]"


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Dispatch one MCP tool call deterministically."""
    if name == "causal_lineage":
        return dict(CAPABILITY_LINEAGE)

    if name == "causal_surgery":
        scm = StructuralCausalModel.from_dict(dict(arguments["scm"]))
        interventions = {str(k): float(v) for k, v in dict(arguments["interventions"]).items()}
        target = str(arguments["target"]) if arguments.get("target") is not None else None
        trace = do_surgery(scm, interventions, target=target).to_dict()
        if "ace_treatment" in arguments and "ace_outcome" in arguments:
            trace["ace"] = average_causal_effect(
                scm,
                str(arguments["ace_treatment"]),
                str(arguments["ace_outcome"]),
                float(arguments.get("x1", 1.0)),
                float(arguments.get("x0", 0.0)),
            )
        return trace

    if name == "causal_counterfactual":
        scm = StructuralCausalModel.from_dict(dict(arguments["scm"]))
        observed = {str(k): float(v) for k, v in dict(arguments["observed"]).items()}
        intervention = {str(k): float(v) for k, v in dict(arguments["intervention"]).items()}
        target = str(arguments["target"])
        return counterfactual_replay(scm, observed, intervention, target).to_dict()

    if name == "causal_backdoor":
        scm = StructuralCausalModel.from_dict(dict(arguments["scm"]))
        treatment = str(arguments["treatment"])
        outcome = str(arguments["outcome"])
        adj = find_minimal_backdoor_set(scm.node_names, scm.edges, treatment, outcome)
        result: dict[str, Any] = {
            "treatment": treatment,
            "outcome": outcome,
            "identifiable": adj is not None,
            "minimal_adjustment_set": adj,
        }
        if "d_sep_z" in arguments:
            z = [str(x) for x in arguments["d_sep_z"]]
            result["d_separated"] = is_d_separated(scm.node_names, scm.edges, treatment, outcome, z)
        if "records" in arguments and adj is not None:
            result["adjustment_analysis"] = backdoor_adjust(
                list(arguments["records"]), treatment, outcome, adj
            )
        return result

    if name == "causal_attribute":
        scm = StructuralCausalModel.from_dict(dict(arguments["scm"]))
        observed = {str(k): float(v) for k, v in dict(arguments["observed"]).items()}
        baseline = {str(k): float(v) for k, v in dict(arguments["baseline"]).items()}
        target = str(arguments["target"])
        cands = [str(c) for c in arguments["candidates"]] if "candidates" in arguments else None
        return shapley_fault_attribution(scm, observed, baseline, target, candidates=cands)

    raise ValueError(f"Unknown tool: {name!r}")


def handle_jsonrpc_request(req: dict[str, Any]) -> dict[str, Any]:
    """Handle a single JSON-RPC 2.0 MCP request."""
    req_id = req.get("id")
    method = str(req.get("method", ""))
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "causal-do", "version": __version__},
                "capabilities": {"tools": {}},
            },
        }
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": t["name"],
                        "description": t["description"],
                        "inputSchema": {"type": "object", "properties": {}},
                    }
                    for t in MCP_TOOLS
                ]
            },
        }
    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        arguments = dict(params.get("arguments") or {})
        try:
            payload = call_tool(tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": _bound_output(payload)}],
                    "isError": False,
                },
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _self_test() -> int:
    init_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tools = list_resp["result"]["tools"]
    scm = {
        "nodes": {
            "Z": {"parents": []},
            "X": {"parents": ["Z"], "weights": {"Z": 1.0}},
            "Y": {"parents": ["X", "Z"], "weights": {"X": 2.0, "Z": 0.5}},
        }
    }
    call_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "causal_surgery",
                "arguments": {"scm": scm, "interventions": {"X": 3.0}, "target": "Y"},
            },
        }
    )
    ok = (
        init_resp["result"]["serverInfo"]["name"] == "causal-do"
        and len(tools) == 5
        and not call_resp["result"]["isError"]
    )
    print(json.dumps({"self_test_ok": ok, "tools": len(tools)}))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    """Run Stdio JSON-RPC 2.0 MCP server or --self-test."""
    args = sys.argv[1:] if argv is None else argv
    if "--self-test" in args:
        return _self_test()

    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            req = json.loads(stripped)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            print(json.dumps(err), flush=True)
            continue
        if "id" not in req:
            continue
        resp = handle_jsonrpc_request(req)
        print(json.dumps(resp), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
