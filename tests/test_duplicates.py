"""Tests for exact duplicate and near-duplicate detection."""

import pandas as pd

from core.exact_duplicates import compute_text_hash, detect_exact_duplicates
from core.near_duplicates import detect_near_duplicates


def test_exact_duplicate_grouping_and_representative():
    df = pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4"],
            "cleaned_text": [
                "Gradient descent updates weights.",
                "  gradient   descent updates weights. ",
                "Transformers use self-attention.",
                "",
            ],
            "is_empty": [False, False, False, True],
        }
    )
    assert compute_text_hash("Hello World") == compute_text_hash("  hello   world ")

    out, stats = detect_exact_duplicates(df)
    assert stats["exact_duplicate_groups"] == 1
    assert stats["exact_duplicate_records"] == 1
    assert bool(out.loc[0, "is_exact_duplicate"]) is False
    assert bool(out.loc[1, "is_exact_duplicate"]) is True
    assert out.loc[1, "exact_dup_representative_id"] == "R1"
    assert bool(out.loc[3, "is_exact_duplicate"]) is False


def test_near_duplicate_detection_fallback_mode():
    df = pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3"],
            "cleaned_text": [
                "Low-Rank Adaptation freezes pretrained weights and trains small rank-decomposition matrices.",
                "Low-Rank Adaptation freezes pretrained weights and trains small rank decomposition matrices.",
                "B-Tree indexes maintain sorted key pointers in SQL databases for fast range lookups.",
            ],
            "is_empty": [False, False, False],
            "is_exact_duplicate": [False, False, False],
        }
    )
    out, stats, _ = detect_near_duplicates(
        df,
        near_dup_threshold=0.80,
        offline_mode=True,
    )
    assert stats["method"] == "lexical_tfidf_fallback"
    assert stats["near_duplicate_records"] >= 1
    assert out["is_near_duplicate"].sum() == 1
    assert bool(out.loc[2, "is_near_duplicate"]) is False
