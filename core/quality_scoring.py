"""Explainable 0-100 quality scoring engine and Keep/Review/Reject decision logic."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import pandas as pd

from config.settings import PipelineConfig

_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")


def _score_completeness(text: str, is_empty: bool, has_html: bool, invalid_chars: int, repeated_chars: int) -> float:
    if is_empty or not text.strip():
        return 0.0
    total_chars = len(text)
    alpha_chars = sum(1 for c in text if c.isalpha())
    alpha_ratio = alpha_chars / max(1, total_chars)

    words = text.split()
    unique_ratio = len(set(w.lower() for w in words)) / max(1, len(words))

    score = 0.55 * min(1.0, alpha_ratio / 0.65) + 0.45 * min(1.0, unique_ratio / 0.50)
    if has_html:
        score -= 0.10
    if invalid_chars > 0:
        score -= min(0.20, invalid_chars * 0.04)
    if repeated_chars > 0:
        score -= min(0.25, repeated_chars * 0.08)
    return round(max(0.0, min(1.0, score)), 4)


def _score_readability(text: str, is_empty: bool, word_count: int) -> float:
    if is_empty or word_count == 0:
        return 0.0
    words = text.split()
    avg_word_len = sum(len(w) for w in words) / max(1, len(words))
    # Ideal average word length ~4.0 - 7.5 chars
    if 3.5 <= avg_word_len <= 8.0:
        word_len_score = 1.0
    elif avg_word_len < 3.5:
        word_len_score = max(0.2, avg_word_len / 3.5)
    else:
        word_len_score = max(0.2, 1.0 - (avg_word_len - 8.0) / 10.0)

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    avg_sent_len = word_count / max(1, len(sentences))
    if 6 <= avg_sent_len <= 32:
        sent_score = 1.0
    elif avg_sent_len < 6:
        sent_score = max(0.35, avg_sent_len / 6.0)
    else:
        sent_score = max(0.30, 1.0 - (avg_sent_len - 32) / 60.0)

    # Penalize excessive uppercase shouting
    alpha = [c for c in text if c.isalpha()]
    upper_ratio = sum(1 for c in alpha if c.isupper()) / max(1, len(alpha))
    caps_penalty = 0.25 if upper_ratio > 0.50 and len(alpha) > 15 else 0.0

    score = 0.5 * word_len_score + 0.5 * sent_score - caps_penalty
    return round(max(0.0, min(1.0, score)), 4)


def _categorize_quality(score: float, cfg: PipelineConfig) -> str:
    if score >= cfg.excellent_threshold:
        return "Excellent"
    if score >= cfg.good_threshold:
        return "Good"
    if score >= cfg.moderate_threshold:
        return "Moderate"
    return "Poor"


def score_and_decide_dataframe(
    df: pd.DataFrame,
    cfg: PipelineConfig,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute deterministic component scores, 0-100 quality score, and Keep/Review/Reject decisions."""
    out = df.copy()
    weights = cfg.weights.normalized(include_domain=cfg.enable_domain_relevance)

    comp_lang: List[float] = []
    comp_len: List[float] = []
    comp_complete: List[float] = []
    comp_read: List[float] = []
    comp_tox: List[float] = []
    comp_uniq: List[float] = []
    comp_domain: List[float] = []

    total_scores: List[float] = []
    categories: List[str] = []
    decisions: List[str] = []
    reasons: List[str] = []

    for row in out.itertuples(index=False):
        text = str(getattr(row, "cleaned_text", "") or "")
        is_empty = bool(getattr(row, "is_empty", False))
        word_count = int(getattr(row, "word_count", 0))
        lang_status = str(getattr(row, "language_status", "uncertain"))
        len_status = str(getattr(row, "length_status", "valid"))
        tox_score = float(getattr(row, "toxicity_score", 0.0))
        is_toxic = bool(getattr(row, "is_toxic", False))
        needs_tox_review = bool(getattr(row, "needs_toxicity_review", False))
        is_exact_dup = bool(getattr(row, "is_exact_duplicate", False))
        is_near_dup = bool(getattr(row, "is_near_duplicate", False))
        is_useful_sim = bool(getattr(row, "is_semantically_similar_useful", False))
        has_html = bool(getattr(row, "has_html", False))
        invalid_chars = int(getattr(row, "invalid_char_count", 0))
        repeated_chars = int(getattr(row, "repeated_char_count", 0))
        pii_detected = bool(getattr(row, "pii_detected", False))
        domain_sim = float(getattr(row, "domain_relevance_score", 0.0))

        # 1. Component sub-scores in [0, 1]
        s_lang = {"match": 1.0, "uncertain": 0.55, "mismatch": 0.10, "empty": 0.0}.get(lang_status, 0.5)

        if len_status == "valid":
            s_len = 1.0
        elif len_status == "empty":
            s_len = 0.0
        elif len_status == "too_short":
            s_len = max(0.15, min(0.65, word_count / max(1, cfg.min_words)))
        else:  # too_long
            s_len = max(0.25, min(0.70, cfg.max_words / max(1, word_count)))

        s_complete = _score_completeness(text, is_empty, has_html, invalid_chars, repeated_chars)
        s_read = _score_readability(text, is_empty, word_count)
        s_tox = 0.0 if is_empty else max(0.0, min(1.0, 1.0 - tox_score * 1.25))

        if is_exact_dup:
            s_uniq = 0.0
        elif is_near_dup:
            s_uniq = 0.25
        elif is_useful_sim:
            s_uniq = 0.85
        else:
            s_uniq = 1.0

        s_dom = min(1.0, domain_sim / 0.55) if cfg.enable_domain_relevance else 0.0

        # Weighted 0-100 score
        score = (
            s_lang * weights["language_suitability"]
            + s_len * weights["length_suitability"]
            + s_complete * weights["content_completeness"]
            + s_read * weights["readability"]
            + s_tox * weights["toxicity_safety"]
            + s_uniq * weights["uniqueness"]
        )
        if cfg.enable_domain_relevance:
            score += s_dom * weights["domain_relevance"]
        if is_empty:
            score = 0.0

        score = round(max(0.0, min(100.0, score)), 2)

        # Store scaled component points (out of their configured weight)
        comp_lang.append(round(s_lang * weights["language_suitability"], 2))
        comp_len.append(round(s_len * weights["length_suitability"], 2))
        comp_complete.append(round(s_complete * weights["content_completeness"], 2))
        comp_read.append(round(s_read * weights["readability"], 2))
        comp_tox.append(round(s_tox * weights["toxicity_safety"], 2))
        comp_uniq.append(round(s_uniq * weights["uniqueness"], 2))
        comp_domain.append(round(s_dom * weights.get("domain_relevance", 0.0), 2))

        total_scores.append(score)
        categories.append(_categorize_quality(score, cfg))

        # 2. Hard exclusion rules vs. Review / Keep ranking
        hard_reasons: List[str] = []
        review_reasons: List[str] = []

        if is_empty:
            hard_reasons.append("Empty or whitespace-only record")
        if is_exact_dup:
            hard_reasons.append(f"Exact duplicate of {getattr(row, 'exact_dup_representative_id', '')}")
        if is_near_dup:
            sim_val = float(getattr(row, "near_dup_similarity", 0.0))
            hard_reasons.append(
                f"Near-duplicate of {getattr(row, 'near_dup_representative_id', '')} (sim={sim_val:.2f})"
            )
        if is_toxic:
            hard_reasons.append(f"Toxicity score {tox_score:.2f} >= threshold {cfg.toxicity_threshold:.2f}")
        if lang_status == "mismatch":
            det_lang = getattr(row, "detected_language", "unknown")
            hard_reasons.append(f"Language mismatch (detected '{det_lang}')")

        if not hard_reasons:
            if needs_tox_review:
                review_reasons.append(f"Borderline toxicity ({tox_score:.2f}) requires human review")
            if lang_status == "uncertain":
                review_reasons.append("Uncertain language detection")
            if len_status in ("too_short", "too_long"):
                review_reasons.append(f"Length outside configured bounds ({len_status}: {word_count} words)")
            if pii_detected and not cfg.redact_pii:
                pii_t = getattr(row, "pii_types", "PII")
                review_reasons.append(f"Unredacted PII detected ({pii_t})")
            if cfg.enable_domain_relevance and domain_sim < cfg.min_domain_relevance:
                review_reasons.append(f"Low domain relevance ({domain_sim:.2f} < {cfg.min_domain_relevance:.2f})")

        if hard_reasons:
            decision = "Reject"
            reason_str = "; ".join(hard_reasons)
        elif score < cfg.review_score_threshold:
            decision = "Reject"
            reason_str = f"Overall quality score ({score:.1f}) below reject threshold ({cfg.review_score_threshold:.1f})"
        elif review_reasons or score < cfg.keep_score_threshold:
            decision = "Review"
            if review_reasons:
                reason_str = "; ".join(review_reasons)
            else:
                reason_str = f"Quality score ({score:.1f}) in review band ({cfg.review_score_threshold:.1f}-{cfg.keep_score_threshold:.1f})"
        else:
            decision = "Keep"
            if is_useful_sim:
                reason_str = f"Passed all checks (score={score:.1f}; semantically related but distinct)"
            else:
                reason_str = f"Passed all quality, uniqueness, and safety checks (score={score:.1f})"

        decisions.append(decision)
        reasons.append(reason_str)

    out["score_language"] = comp_lang
    out["score_length"] = comp_len
    out["score_completeness"] = comp_complete
    out["score_readability"] = comp_read
    out["score_toxicity_safety"] = comp_tox
    out["score_uniqueness"] = comp_uniq
    out["score_domain"] = comp_domain
    out["quality_score"] = total_scores
    out["quality_category"] = categories
    out["automated_decision"] = decisions
    out["final_decision"] = decisions
    out["decision_reason"] = reasons
    out["human_override"] = False

    dec_counts = out["final_decision"].value_counts().to_dict()
    cat_counts = out["quality_category"].value_counts().to_dict()
    stats = {
        "avg_quality_score": round(float(out["quality_score"].mean()), 2) if len(out) > 0 else 0.0,
        "decision_counts": {str(k): int(v) for k, v in dec_counts.items()},
        "category_counts": {str(k): int(v) for k, v in cat_counts.items()},
        "normalized_weights": {k: round(v, 2) for k, v in weights.items()},
    }
    return out, stats
