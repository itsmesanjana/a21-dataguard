"""Benchmark query dataset loader and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def load_benchmark_queries(path: Path | str) -> List[Dict[str, Any]]:
    """Load benchmark queries and ground-truth relevant record IDs from JSON."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Benchmark query file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        payload = json.load(f)
    queries = payload.get("queries", [])
    if not isinstance(queries, list) or not queries:
        raise ValueError("Benchmark file contains no queries.")
    return queries
