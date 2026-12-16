"""Text length calculation and configurable length filtering."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import pandas as pd


def evaluate_text_length(
    text: str,
    min_chars: int = 30,
    max_chars: int = 8000,
    min_words: int = 10,
    max_words: int = 500,
) -> Dict[str, Any]:
    """Compute character, word, and approximate token counts with threshold checks."""
    cleaned = (text or "").strip()
    char_count = len(cleaned)
    words = cleaned.split() if cleaned else []
    word_count = len(words)
    # Standard subword BPE approximation (~1.33 tokens per English whitespace word)
    approx_tokens = int(round(word_count * 1.33)) if word_count > 0 else 0

    if char_count == 0 or word_count == 0:
        status = "empty"
        passes = False
    elif char_count < min_chars or word_count < min_words:
        status = "too_short"
        passes = False
    elif char_count > max_chars or word_count > max_words:
        status = "too_long"
        passes = False
    else:
        status = "valid"
        passes = True

    return {
        "char_count": char_count,
        "word_count": word_count,
        "approx_token_count": approx_tokens,
        "length_status": status,
        "passes_length_filter": passes,
    }


def apply_length_filter(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    min_chars: int = 30,
    max_chars: int = 8000,
    min_words: int = 10,
    max_words: int = 500,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate length metrics and filter decisions for all rows in a DataFrame."""
    out = df.copy()
    results = [
        evaluate_text_length(
            str(t) if t is not None else "",
            min_chars=min_chars,
            max_chars=max_chars,
            min_words=min_words,
            max_words=max_words,
        )
        for t in out[text_col].tolist()
    ]

    out["char_count"] = [r["char_count"] for r in results]
    out["word_count"] = [r["word_count"] for r in results]
    out["approx_token_count"] = [r["approx_token_count"] for r in results]
    out["length_status"] = [r["length_status"] for r in results]
    out["passes_length_filter"] = [r["passes_length_filter"] for r in results]

    counts = out["length_status"].value_counts().to_dict()
    stats = {
        "valid_count": int(counts.get("valid", 0)),
        "too_short_count": int(counts.get("too_short", 0)),
        "too_long_count": int(counts.get("too_long", 0)),
        "empty_count": int(counts.get("empty", 0)),
        "avg_word_count": float(out["word_count"].mean()) if len(out) > 0 else 0.0,
    }
    return out, stats
