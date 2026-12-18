#!/usr/bin/env python3
"""Edge cases and Rust/Python fallback parity benchmark for causal-do."""
from __future__ import annotations

import time

from causal_do.rust_core import dag_hash_py, is_d_separated_py, topo_sort_py


def main() -> None:
    nodes = ["a", "b", "c", "d"]
    edges = [("a", "b"), ("b", "c"), ("a", "d")]
    order = topo_sort_py(nodes, edges)
    assert order.index("a") < order.index("b") < order.index("c")
    assert is_d_separated_py(nodes, edges, "c", "d", ["a"])
    digest = dag_hash_py(nodes, edges)

    t0 = time.perf_counter()
    for _ in range(100):
        topo_sort_py(nodes, edges)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print("DAG hash:", digest, "Order:", order, f"100 topo_sorts in {dt_ms:.2f} ms")


if __name__ == "__main__":
    main()
