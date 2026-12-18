"""Subprocess JSON-over-stdio worker client for causal-do Pure Safe Rust core."""

from __future__ import annotations

from .bridge import find_worker_binary, call_worker

__all__ = ['find_worker_binary', 'call_worker']
