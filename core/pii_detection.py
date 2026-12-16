"""Bonus A: PII detection and configurable redaction."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import pandas as pd

PII_PATTERNS: Dict[str, Tuple[re.Pattern[str], str]] = {
    "EMAIL": (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    "PHONE": (re.compile(r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\d)"), "[PHONE]"),
    "SSN": (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    "CREDIT_CARD": (re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[CARD]"),
    "IP_ADDRESS": (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[IP]"),
}


def scan_and_redact_pii(text: str, redact: bool = False) -> Dict[str, Any]:
    """Detect common PII patterns in text and optionally redact them."""
    if not text:
        return {"pii_detected": False, "pii_types": [], "pii_count": 0, "redacted_text": text}

    found_types: List[str] = []
    total_hits = 0
    working = text

    for label, (pattern, placeholder) in PII_PATTERNS.items():
        matches = pattern.findall(working)
        if matches:
            found_types.append(label)
            total_hits += len(matches)
            if redact:
                working = pattern.sub(placeholder, working)

    return {
        "pii_detected": total_hits > 0,
        "pii_types": found_types,
        "pii_count": total_hits,
        "redacted_text": working,
    }


def apply_pii_detection(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    redact: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run PII detection (and optional redaction) across a DataFrame."""
    out = df.copy()
    results = [scan_and_redact_pii(str(t) if t is not None else "", redact=redact) for t in out[text_col].tolist()]

    out["pii_detected"] = [r["pii_detected"] for r in results]
    out["pii_types"] = [", ".join(r["pii_types"]) if r["pii_types"] else "" for r in results]
    out["pii_count"] = [r["pii_count"] for r in results]
    if redact:
        out[text_col] = [r["redacted_text"] for r in results]

    stats = {
        "records_with_pii": int(out["pii_detected"].sum()),
        "total_pii_matches": int(out["pii_count"].sum()),
        "redacted": bool(redact),
    }
    return out, stats
