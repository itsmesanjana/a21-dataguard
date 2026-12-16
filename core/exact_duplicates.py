"""Exact duplicate detection using normalized SHA-256 hashing."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict

import pandas as pd

_PUNCT_SPACE_RE = re.compile(r"\s+")


def normalize_for_hash(text: str) -> str:
    """Normalize text deterministically before hashing."""
    if not text:
        return ""
    return _PUNCT_SPACE_RE.sub(" ", text.strip().lower())


def compute_text_hash(text: str) -> str:
    """Compute a stable SHA-256 hex digest of normalized text."""
    normalized = normalize_for_hash(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def detect_exact_duplicates(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    id_col: str = "record_id",
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Identify exact duplicate groups, keeping the first occurrence as representative."""
    out = df.copy()
    hashes = [compute_text_hash(str(t) if t is not None else "") for t in out[text_col].tolist()]
    out["text_hash"] = hashes

    is_empty_series = out["is_empty"] if "is_empty" in out.columns else out[text_col].astype(str).str.strip().eq("")

    # Only non-empty records participate in duplicate grouping
    hash_to_group: Dict[str, str] = {}
    hash_to_rep: Dict[str, str] = {}
    group_counter = 0

    group_ids: list[str] = []
    rep_ids: list[str] = []
    is_dup_flags: list[bool] = []

    # First count occurrences of each non-empty hash
    non_empty_hashes = [h for h, empty in zip(hashes, is_empty_series.tolist()) if not empty]
    hash_counts: Dict[str, int] = {}
    for h in non_empty_hashes:
        hash_counts[h] = hash_counts.get(h, 0) + 1

    for rec_id, h, empty in zip(out[id_col].astype(str).tolist(), hashes, is_empty_series.tolist()):
        if empty or hash_counts.get(h, 0) <= 1:
            group_ids.append("")
            rep_ids.append("")
            is_dup_flags.append(False)
            continue

        if h not in hash_to_group:
            group_counter += 1
            hash_to_group[h] = f"EXACT-{group_counter:04d}"
            hash_to_rep[h] = rec_id
            group_ids.append(hash_to_group[h])
            rep_ids.append(rec_id)
            is_dup_flags.append(False)  # Representative kept
        else:
            group_ids.append(hash_to_group[h])
            rep_ids.append(hash_to_rep[h])
            is_dup_flags.append(True)  # Duplicate flagged

    out["exact_dup_group_id"] = group_ids
    out["exact_dup_representative_id"] = rep_ids
    out["is_exact_duplicate"] = is_dup_flags

    stats = {
        "total_records": int(len(out)),
        "exact_duplicate_groups": int(group_counter),
        "exact_duplicate_records": int(sum(is_dup_flags)),
        "unique_non_empty_hashes": int(len(hash_counts)),
    }
    return out, stats
