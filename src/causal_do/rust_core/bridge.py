"""Subprocess JSON-over-stdio bridge (shell=False) to causal-do-worker with 1:1 Python fallback."""

from __future__ import annotations

import atexit
import heapq
import json
import subprocess  # nosec B404
import threading
from collections import deque
from pathlib import Path
from typing import Any

_BIN_NAME = "causal-do-worker"
_LOCK = threading.Lock()
_PROC: subprocess.Popen[str] | None = None


def find_worker_binary() -> Path | None:
    """Locate the compiled release causal-do-worker binary if present."""
    repo_root = Path(__file__).resolve().parents[3]
    candidate = repo_root / "rust" / "target" / "release" / _BIN_NAME
    return candidate if candidate.is_file() else None


def _stop_worker() -> None:
    global _PROC
    if _PROC is not None and _PROC.poll() is None:
        _PROC.terminate()
        try:
            _PROC.wait(timeout=2)
        except subprocess.TimeoutExpired:
            _PROC.kill()
    _PROC = None


atexit.register(_stop_worker)


def call_worker(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Send a JSON request line to the persistent Rust worker (shell=False)."""
    binary = find_worker_binary()
    if binary is None:
        return None
    line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)

    global _PROC
    with _LOCK:
        if _PROC is None or _PROC.poll() is not None:
            _PROC = subprocess.Popen(  # nosec B603
                [str(binary), "--worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                shell=False,
                text=True,
                encoding="utf-8",
            )
        if _PROC.stdin is None or _PROC.stdout is None:
            return None
        try:
            _PROC.stdin.write(line + "\n")
            _PROC.stdin.flush()
            reply = _PROC.stdout.readline().strip()
        except OSError:
            _stop_worker()
            return None

    if not reply:
        return None
    try:
        parsed = json.loads(reply)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def fnv1a_64_hex_py(data: bytes) -> str:
    """Compute deterministic 64-bit FNV-1a hex digest."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def dag_hash_py(nodes: list[str], edges: list[tuple[str, str]]) -> str:
    """Compute canonical FNV-1a 64-bit hash of a DAG matching Rust 1:1."""
    sorted_nodes = sorted(set(nodes))
    sorted_edges = sorted(set(edges))
    parts: list[str] = []
    for n in sorted_nodes:
        parts.append(f"N:{n}\n")
    for u, v in sorted_edges:
        parts.append(f"E:{u}->{v}\n")
    return fnv1a_64_hex_py("".join(parts).encode("utf-8"))


def topo_sort_py(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:
    """Deterministic Kahn topological sort with lexicographical tie-breaking."""
    node_set: set[str] = set(nodes)
    for u, v in edges:
        node_set.add(u)
        node_set.add(v)

    in_deg: dict[str, int] = {n: 0 for n in node_set}
    adj: dict[str, set[str]] = {n: set() for n in node_set}

    for u, v in edges:
        if u == v:
            raise ValueError(f"self-loop detected on node '{u}'")
        if v not in adj[u]:
            adj[u].add(v)
            in_deg[v] += 1

    ready: list[str] = [n for n, deg in in_deg.items() if deg == 0]
    heapq.heapify(ready)

    order: list[str] = []
    while ready:
        u = heapq.heappop(ready)
        order.append(u)
        for v in sorted(adj[u]):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                heapq.heappush(ready, v)

    if len(order) != len(node_set):
        raise ValueError("cycle detected in causal graph")
    return order


def graph_surgery_py(
    nodes: list[str],
    edges: list[tuple[str, str]],
    intervened: list[str],
) -> tuple[list[tuple[str, str]], list[str], str]:
    """Pure-Python do(X=x) graph surgery matching Rust 1:1."""
    all_nodes = sorted(set(nodes) | {u for u, _ in edges} | {v for _, v in edges})
    topo_sort_py(all_nodes, edges)
    intervened_set = set(intervened)
    surviving = sorted({(u, v) for u, v in edges if v not in intervened_set})
    order = topo_sort_py(all_nodes, surviving)
    h = dag_hash_py(all_nodes, surviving)
    return surviving, order, h


def is_d_separated_py(
    nodes: list[str],
    edges: list[tuple[str, str]],
    x: str,
    y: str,
    z: list[str],
) -> bool:
    """Exact Bayes-Ball d-separation algorithm matching Rust 1:1."""
    all_nodes = sorted(set(nodes) | {u for u, _ in edges} | {v for _, v in edges})
    topo_sort_py(all_nodes, edges)
    node_set = set(all_nodes)
    if x not in node_set:
        raise ValueError(f"unknown node '{x}'")
    if y not in node_set:
        raise ValueError(f"unknown node '{y}'")
    if x == y:
        return False

    parents: dict[str, set[str]] = {n: set() for n in all_nodes}
    children: dict[str, set[str]] = {n: set() for n in all_nodes}
    for u, v in edges:
        children[u].add(v)
        parents[v].add(u)

    z_set = set(z)
    ancestors_of_z: set[str] = set()
    q: deque[str] = deque(z_set)
    while q:
        cur = q.popleft()
        if cur not in ancestors_of_z:
            ancestors_of_z.add(cur)
            for p in parents.get(cur, ()):
                if p not in ancestors_of_z:
                    q.append(p)

    visited: set[tuple[str, bool]] = set()
    reachable: set[str] = set()
    bfs: deque[tuple[str, bool]] = deque([(x, True), (x, False)])

    while bfs:
        node, from_child = bfs.popleft()
        if (node, from_child) in visited:
            continue
        visited.add((node, from_child))
        reachable.add(node)
        in_z = node in z_set

        if from_child and not in_z:
            for p in parents[node]:
                bfs.append((p, True))
            for c in children[node]:
                bfs.append((c, False))
        elif not from_child:
            if not in_z:
                for c in children[node]:
                    bfs.append((c, False))
            if node in ancestors_of_z:
                for p in parents[node]:
                    bfs.append((p, True))

    return y not in reachable


def dag_hash(nodes: list[str], edges: list[tuple[str, str]]) -> str:
    """Compute canonical FNV-1a 64-bit hash of a DAG."""
    return dag_hash_py(nodes, edges)


def topo_sort(
    nodes: list[str], edges: list[tuple[str, str]], *, use_rust: bool = True
) -> list[str]:
    """Topological sort using Rust worker when available, else Python fallback."""
    if use_rust:
        res = call_worker(
            {
                "op": "topo_sort",
                "nodes": list(nodes),
                "edges": [[u, v] for u, v in edges],
            }
        )
        if res is not None:
            if res.get("ok"):
                return [str(n) for n in res["topo_order"]]
            raise ValueError(str(res.get("error", "rust worker error")))
    return topo_sort_py(nodes, edges)


def rust_graph_surgery(
    nodes: list[str],
    edges: list[tuple[str, str]],
    intervened: list[str],
    *,
    use_rust: bool = True,
) -> tuple[list[tuple[str, str]], list[str], str]:
    """Perform DAG graph surgery using Rust worker when available, else Python fallback."""
    if use_rust:
        res = call_worker(
            {
                "op": "surgery",
                "nodes": list(nodes),
                "edges": [[u, v] for u, v in edges],
                "intervened": list(intervened),
            }
        )
        if res is not None:
            if res.get("ok"):
                surviving = [(str(pair[0]), str(pair[1])) for pair in res["edges"]]
                order = [str(n) for n in res["topo_order"]]
                h = str(res["dag_hash"])
                return surviving, order, h
            raise ValueError(str(res.get("error", "rust worker error")))
    return graph_surgery_py(nodes, edges, intervened)


def is_d_separated(
    nodes: list[str],
    edges: list[tuple[str, str]],
    x: str,
    y: str,
    z: list[str],
    *,
    use_rust: bool = True,
) -> bool:
    """Test d-separation using Rust worker when available, else Python fallback."""
    if use_rust:
        res = call_worker(
            {
                "op": "d_sep",
                "nodes": list(nodes),
                "edges": [[u, v] for u, v in edges],
                "x": x,
                "y": y,
                "z": list(z),
            }
        )
        if res is not None:
            if res.get("ok"):
                return bool(res["d_separated"])
            raise ValueError(str(res.get("error", "rust worker error")))
    return is_d_separated_py(nodes, edges, x, y, z)
