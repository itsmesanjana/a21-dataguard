"""Language detection module using langdetect with confidence and uncertainty handling."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect_langs

# Ensure deterministic language detection results
DetectorFactory.seed = 0


def detect_record_language(
    text: str,
    target_language: str = "en",
    allow_multiple_languages: bool = False,
    allowed_languages: Optional[List[str]] = None,
    min_confidence: float = 0.65,
) -> Dict[str, Any]:
    """Detect language and confidence for a single text record."""
    cleaned = (text or "").strip()
    if not cleaned:
        return {
            "detected_language": "unknown",
            "language_confidence": 0.0,
            "language_match": False,
            "language_uncertain": True,
            "language_status": "empty",
        }

    # Very short strings (< 15 chars or < 3 words) are inherently unreliable for n-gram langdetect
    if len(cleaned) < 15 or len(cleaned.split()) < 3:
        return {
            "detected_language": "uncertain",
            "language_confidence": 0.0,
            "language_match": False,
            "language_uncertain": True,
            "language_status": "uncertain",
        }

    try:
        candidates = detect_langs(cleaned)
        if not candidates:
            raise LangDetectException(0, "No language candidates")
        top = candidates[0]
        lang = str(top.lang)
        conf = float(top.prob)
    except LangDetectException:
        return {
            "detected_language": "unknown",
            "language_confidence": 0.0,
            "language_match": False,
            "language_uncertain": True,
            "language_status": "uncertain",
        }

    uncertain = conf < min_confidence
    accepted = set(allowed_languages or [target_language]) if allow_multiple_languages else {target_language}
    matches_target = lang in accepted

    if uncertain:
        status = "uncertain"
    elif matches_target:
        status = "match"
    else:
        status = "mismatch"

    return {
        "detected_language": lang,
        "language_confidence": round(conf, 4),
        "language_match": bool(matches_target and not uncertain),
        "language_uncertain": bool(uncertain),
        "language_status": status,
    }


def detect_languages_dataframe(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    target_language: str = "en",
    allow_multiple_languages: bool = False,
    allowed_languages: Optional[List[str]] = None,
    min_confidence: float = 0.65,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run language detection across all rows in a DataFrame."""
    out = df.copy()
    results = [
        detect_record_language(
            str(t) if t is not None else "",
            target_language=target_language,
            allow_multiple_languages=allow_multiple_languages,
            allowed_languages=allowed_languages,
            min_confidence=min_confidence,
        )
        for t in out[text_col].tolist()
    ]

    out["detected_language"] = [r["detected_language"] for r in results]
    out["language_confidence"] = [r["language_confidence"] for r in results]
    out["language_match"] = [r["language_match"] for r in results]
    out["language_uncertain"] = [r["language_uncertain"] for r in results]
    out["language_status"] = [r["language_status"] for r in results]

    status_counts = out["language_status"].value_counts().to_dict()
    stats = {
        "match_count": int(status_counts.get("match", 0)),
        "mismatch_count": int(status_counts.get("mismatch", 0)),
        "uncertain_count": int(status_counts.get("uncertain", 0)),
        "empty_count": int(status_counts.get("empty", 0)),
        "language_distribution": {str(k): int(v) for k, v in out["detected_language"].value_counts().to_dict().items()},
    }
    return out, stats
