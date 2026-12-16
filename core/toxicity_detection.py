"""Toxicity detection using Detoxify ML classifier with explicit fallback."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from utils.logging_config import get_logger

logger = get_logger(__name__)

TOXICITY_CATEGORIES = (
    "toxicity",
    "severe_toxicity",
    "obscene",
    "threat",
    "insult",
    "identity_attack",
)

# Explicitly labelled fallback lexicon (only used when Detoxify model cannot load)
_FALLBACK_SEVERE_RE = re.compile(r"\b(kill|burn the servers|jump off a cliff|die|scum)\b", re.IGNORECASE)
_FALLBACK_INSULT_RE = re.compile(r"\b(idiot|idiots|moron|morons|loser|losers|fools|stupid|trash|garbage|pathetic|worthless)\b", re.IGNORECASE)
_FALLBACK_OBSCENE_RE = re.compile(r"\b(crap|damn|shut up|shut your)\b", re.IGNORECASE)


@lru_cache(maxsize=2)
def _load_detoxify(model_type: str = "original"):
    from detoxify import Detoxify

    return Detoxify(model_type)


def _heuristic_toxicity_scores(text: str) -> Dict[str, float]:
    """Explicitly non-ML keyword fallback when Detoxify cannot be loaded."""
    if not text or not text.strip():
        return {cat: 0.0 for cat in TOXICITY_CATEGORIES}

    severe_hits = len(_FALLBACK_SEVERE_RE.findall(text))
    insult_hits = len(_FALLBACK_INSULT_RE.findall(text))
    obscene_hits = len(_FALLBACK_OBSCENE_RE.findall(text))

    insult = min(0.95, insult_hits * 0.35)
    obscene = min(0.90, obscene_hits * 0.35)
    threat = min(0.90, severe_hits * 0.45)
    severe_tox = min(0.85, (severe_hits * 0.35) + (0.15 if insult_hits >= 2 else 0.0))
    toxicity = min(0.98, max(insult, obscene, threat, 0.25 * (insult_hits + obscene_hits + severe_hits)))

    return {
        "toxicity": round(float(toxicity), 4),
        "severe_toxicity": round(float(severe_tox), 4),
        "obscene": round(float(obscene), 4),
        "threat": round(float(threat), 4),
        "insult": round(float(insult), 4),
        "identity_attack": 0.0,
    }


def detect_toxicity_dataframe(
    df: pd.DataFrame,
    text_col: str = "cleaned_text",
    toxicity_threshold: float = 0.50,
    review_threshold: float = 0.30,
    batch_size: int = 32,
    model_type: str = "original",
    offline_mode: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Score toxicity across all records using Detoxify or an explicit fallback."""
    out = df.copy()
    n = len(out)

    for cat in TOXICITY_CATEGORIES:
        out[f"tox_{cat}"] = 0.0
    out["toxicity_score"] = 0.0
    out["is_toxic"] = False
    out["needs_toxicity_review"] = False
    out["toxicity_prediction_source"] = "none"

    if n == 0:
        return out, {
            "source": "none",
            "warning": None,
            "toxic_count": 0,
            "review_count": 0,
            "avg_toxicity": 0.0,
        }

    is_empty = out["is_empty"].tolist() if "is_empty" in out.columns else [not bool(str(t).strip()) for t in out[text_col]]
    non_empty_idx = [i for i, empty in enumerate(is_empty) if not empty]

    warning_msg: Optional[str] = None
    source_label = "detoxify_ml_model"
    model = None

    if offline_mode:
        source_label = "heuristic_keyword_fallback"
        warning_msg = (
            "Offline mode enabled: Detoxify ML model was skipped. "
            "Toxicity scores are from the explicitly labelled keyword heuristic fallback."
        )
    else:
        try:
            model = _load_detoxify(model_type)
        except Exception as exc:
            source_label = "heuristic_keyword_fallback"
            warning_msg = (
                f"Could not load Detoxify ML model ({type(exc).__name__}). "
                "Using explicitly labelled keyword heuristic fallback (NOT an ML prediction)."
            )
            logger.warning(warning_msg)

    scores_by_cat: Dict[str, List[float]] = {cat: [0.0] * n for cat in TOXICITY_CATEGORIES}

    if model is not None and non_empty_idx:
        texts = [str(out.iloc[i][text_col]) for i in non_empty_idx]
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            batch_indices = non_empty_idx[start : start + batch_size]
            preds = model.predict(batch_texts)
            for offset, orig_i in enumerate(batch_indices):
                for cat in TOXICITY_CATEGORIES:
                    val = float(preds.get(cat, [0.0] * len(batch_texts))[offset])
                    scores_by_cat[cat][orig_i] = round(val, 4)
    elif non_empty_idx:
        for orig_i in non_empty_idx:
            text_val = str(out.iloc[orig_i][text_col])
            heur = _heuristic_toxicity_scores(text_val)
            for cat in TOXICITY_CATEGORIES:
                scores_by_cat[cat][orig_i] = heur[cat]

    for cat in TOXICITY_CATEGORIES:
        out[f"tox_{cat}"] = scores_by_cat[cat]

    overall_scores = [
        round(max(scores_by_cat[cat][i] for cat in TOXICITY_CATEGORIES), 4) if not is_empty[i] else 0.0
        for i in range(n)
    ]
    out["toxicity_score"] = overall_scores
    out["is_toxic"] = [s >= toxicity_threshold for s in overall_scores]
    out["needs_toxicity_review"] = [review_threshold <= s < toxicity_threshold for s in overall_scores]
    out["toxicity_prediction_source"] = [source_label if not is_empty[i] else "empty_skipped" for i in range(n)]

    stats = {
        "source": source_label,
        "warning": warning_msg,
        "toxic_count": int(out["is_toxic"].sum()),
        "review_count": int(out["needs_toxicity_review"].sum()),
        "avg_toxicity": float(out["toxicity_score"].mean()) if n > 0 else 0.0,
    }
    return out, stats
