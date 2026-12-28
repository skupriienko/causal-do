"""Command-line interface for causal-do."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import CAPABILITY_LINEAGE, __version__
from .attribution import shapley_fault_attribution
from .backdoor import find_minimal_backdoor_set
from .counterfactual import counterfactual_replay
from .rust_core import call_worker, find_worker_binary
from .surgery import StructuralCausalModel, do_surgery


def _load_json(raw_or_path: str) -> dict[str, Any]:
    candidate = Path(raw_or_path)
    if candidate.is_file():
        data = json.loads(candidate.read_text(encoding="utf-8"))
    else:
        data = json.loads(raw_or_path)
    if not isinstance(data, dict):
        raise TypeError("JSON input must be an object")
    return data


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    for key, val in payload.items():
        print(f"{key}: {val}")


def _cmd_doctor() -> dict[str, Any]:
    binary = find_worker_binary()
    rust_ok = False
    if binary is not None:
        resp = call_worker({"op": "ping"})
        rust_ok = bool(resp and resp.get("ok"))
    return {
        "package": "causal-do",
        "version": __version__,
        "python_version": sys.version.split()[0],
        "rust_worker_found": binary is not None,
        "rust_worker_path": str(binary) if binary else None,
        "rust_worker_healthy": rust_ok,
        "fallback_mode": "python" if not rust_ok else "rust",
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the causal-do CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="causal-do",
        description="Interventional Causal Twin & Counterfactual Incident Attribution Engine",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "lineage", help="Show capability lineage metadata (CAP-312..315 -> PROTO-V49-01)"
    )
    sub.add_parser("doctor", help="Check Rust worker and runtime environment health")

    p_surg = sub.add_parser("surgery", help="Run do(X=x) graph surgery on an SCM JSON spec")
    p_surg.add_argument("--scm", required=True, help="SCM JSON file path or inline JSON string")
    p_surg.add_argument("--do", required=True, help="Interventions JSON object, e.g. '{\"X\": 1}'")
    p_surg.add_argument("--target", default=None, help="Optional target node")

    p_cf = sub.add_parser("counterfactual", help="Run Pearl 3-step counterfactual incident replay")
    p_cf.add_argument("--scm", required=True, help="SCM JSON file path or inline JSON string")
    p_cf.add_argument("--observed", required=True, help="Observed trace JSON object")
    p_cf.add_argument("--do", required=True, help="Counterfactual intervention JSON object")
    p_cf.add_argument("--target", required=True, help="Target outcome node")

    p_bd = sub.add_parser("backdoor", help="Solve minimal backdoor confounder adjustment set")
    p_bd.add_argument("--scm", required=True, help="SCM JSON file path or inline JSON string")
    p_bd.add_argument("--treatment", required=True, help="Treatment node")
    p_bd.add_argument("--outcome", required=True, help="Outcome node")

    p_attr = sub.add_parser("attribute", help="Compute interventional Shapley fault attribution")
    p_attr.add_argument("--scm", required=True, help="SCM JSON file path or inline JSON string")
    p_attr.add_argument("--observed", required=True, help="Observed incident JSON object")
    p_attr.add_argument("--baseline", required=True, help="Healthy baseline JSON object")
    p_attr.add_argument("--target", required=True, help="Target failure metric node")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for causal-do."""
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(args.json)

    if args.command == "lineage":
        _emit(dict(CAPABILITY_LINEAGE), as_json)
        return 0
    if args.command == "doctor":
        _emit(_cmd_doctor(), as_json)
        return 0
    if args.command == "surgery":
        scm = StructuralCausalModel.from_dict(_load_json(args.scm))
        interventions = {k: float(v) for k, v in _load_json(args.do).items()}
        res = do_surgery(scm, interventions, target=args.target).to_dict()
        _emit(res, as_json)
        return 0
    if args.command == "counterfactual":
        scm = StructuralCausalModel.from_dict(_load_json(args.scm))
        observed = {k: float(v) for k, v in _load_json(args.observed).items()}
        intervention = {k: float(v) for k, v in _load_json(args.do).items()}
        res = counterfactual_replay(scm, observed, intervention, args.target).to_dict()
        _emit(res, as_json)
        return 0
    if args.command == "backdoor":
        scm = StructuralCausalModel.from_dict(_load_json(args.scm))
        adj = find_minimal_backdoor_set(scm.node_names, scm.edges, args.treatment, args.outcome)
        _emit(
            {
                "treatment": args.treatment,
                "outcome": args.outcome,
                "identifiable": adj is not None,
                "minimal_adjustment_set": adj,
            },
            as_json,
        )
        return 0
    if args.command == "attribute":
        scm = StructuralCausalModel.from_dict(_load_json(args.scm))
        observed = {k: float(v) for k, v in _load_json(args.observed).items()}
        baseline = {k: float(v) for k, v in _load_json(args.baseline).items()}
        res = shapley_fault_attribution(scm, observed, baseline, args.target)
        _emit(res, as_json)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
