"""Information retrieval evaluation metrics (Precision@K, Recall@K, MRR, Hit Rate@K)."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Set


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Fraction of top-K retrieved items that are relevant."""
    if k <= 0:
        return 0.0
    top_k = list(retrieved_ids[:k])
    if not top_k:
        return 0.0
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / len(top_k)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """Fraction of all relevant items retrieved within top-K."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = list(retrieved_ids[:k])
    hits = sum(1 for rid in top_k if rid in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int | None = None) -> float:
    """1 / rank of the first relevant item (1-indexed), or 0.0 if none found."""
    pool = retrieved_ids[:k] if k is not None else retrieved_ids
    for rank, rid in enumerate(pool, start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: Set[str], k: int) -> float:
    """1.0 if at least one relevant item appears in top-K, else 0.0."""
    if k <= 0 or not relevant_ids:
        return 0.0
    return 1.0 if any(rid in relevant_ids for rid in retrieved_ids[:k]) else 0.0


def mean_metric(values: Iterable[float]) -> float:
    vals: List[float] = list(values)
    return sum(vals) / len(vals) if vals else 0.0
