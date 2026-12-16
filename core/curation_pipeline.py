"""Central data curation pipeline orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import PipelineConfig
from core.domain_relevance import score_domain_relevance
from core.exact_duplicates import detect_exact_duplicates
from core.language_detection import detect_languages_dataframe
from core.length_filter import apply_length_filter
from core.near_duplicates import detect_near_duplicates
from core.pii_detection import apply_pii_detection
from core.preprocessing import preprocess_dataframe
from core.quality_scoring import score_and_decide_dataframe
from core.toxicity_detection import detect_toxicity_dataframe
from utils.logging_config import get_logger

logger = get_logger(__name__)

ProgressCallback = Optional[Callable[[int, str], None]]


@dataclass
class CurationResult:
    """Complete output of a curation pipeline execution."""

    dataset_name: str
    processed_df: pd.DataFrame
    curated_df: pd.DataFrame
    report_card: Dict[str, Any]
    embeddings: Optional[np.ndarray] = None
    warnings: List[str] = field(default_factory=list)
    duration_seconds: float = 0.0


def build_report_card(df: pd.DataFrame, stage_stats: Dict[str, Any], duration_seconds: float) -> Dict[str, Any]:
    """Build an authentic dataset quality report card from actual processed records."""
    total = int(len(df))
    kept = int((df["final_decision"] == "Keep").sum()) if total > 0 else 0
    review = int((df["final_decision"] == "Review").sum()) if total > 0 else 0
    rejected = int((df["final_decision"] == "Reject").sum()) if total > 0 else 0

    curated_mask = df["final_decision"] == "Keep"
    curated_avg_score = round(float(df.loc[curated_mask, "quality_score"].mean()), 2) if kept > 0 else 0.0
    raw_avg_score = round(float(df["quality_score"].mean()), 2) if total > 0 else 0.0

    retention_pct = round((kept / total) * 100.0, 2) if total > 0 else 0.0
    removal_pct = round(((total - kept) / total) * 100.0, 2) if total > 0 else 0.0

    # Primary removal/flagging reason breakdown
    reason_breakdown = {
        "Empty Records": int(df["is_empty"].sum()) if "is_empty" in df.columns else 0,
        "Exact Duplicates": int(df["is_exact_duplicate"].sum()) if "is_exact_duplicate" in df.columns else 0,
        "Near-Duplicates": int(df["is_near_duplicate"].sum()) if "is_near_duplicate" in df.columns else 0,
        "Language Mismatches": int((df["language_status"] == "mismatch").sum()) if "language_status" in df.columns else 0,
        "Language Uncertain": int((df["language_status"] == "uncertain").sum()) if "language_status" in df.columns else 0,
        "Too Short": int((df["length_status"] == "too_short").sum()) if "length_status" in df.columns else 0,
        "Too Long": int((df["length_status"] == "too_long").sum()) if "length_status" in df.columns else 0,
        "Toxic Flagged": int(df["is_toxic"].sum()) if "is_toxic" in df.columns else 0,
        "Toxicity Review": int(df["needs_toxicity_review"].sum()) if "needs_toxicity_review" in df.columns else 0,
        "PII Detected": int(df["pii_detected"].sum()) if "pii_detected" in df.columns else 0,
    }

    category_dist = (
        {str(k): int(v) for k, v in df["quality_category"].value_counts().to_dict().items()}
        if "quality_category" in df.columns
        else {}
    )

    return {
        "original_record_count": total,
        "curated_record_count": kept,
        "review_record_count": review,
        "rejected_record_count": rejected,
        "retention_percentage": retention_pct,
        "removal_percentage": removal_pct,
        "raw_avg_quality_score": raw_avg_score,
        "curated_avg_quality_score": curated_avg_score,
        "exact_duplicates_detected": reason_breakdown["Exact Duplicates"],
        "near_duplicates_detected": reason_breakdown["Near-Duplicates"],
        "empty_records": reason_breakdown["Empty Records"],
        "language_mismatches": reason_breakdown["Language Mismatches"],
        "toxic_records_flagged": reason_breakdown["Toxic Flagged"],
        "pii_records_detected": reason_breakdown["PII Detected"],
        "category_distribution": category_dist,
        "reason_breakdown": reason_breakdown,
        "duration_seconds": round(duration_seconds, 2),
        "stage_stats": stage_stats,
    }


def run_curation_pipeline(
    df: pd.DataFrame,
    config: PipelineConfig,
    dataset_name: str = "dataset",
    progress_callback: ProgressCallback = None,
    offline_mode: bool = False,
    cached_embeddings: Optional[np.ndarray] = None,
) -> CurationResult:
    """Execute the full end-to-end A21 DataGuard curation pipeline."""
    start_time = time.perf_counter()
    warnings: List[str] = []
    stage_stats: Dict[str, Any] = {}

    def _notify(pct: int, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(pct, msg)

    logger.info("Starting curation pipeline for '%s' (%d records)", dataset_name, len(df))

    # 1. Preprocessing
    _notify(10, "Cleaning and normalizing text...")
    working = preprocess_dataframe(
        df,
        source_col="original_text",
        remove_html=config.remove_html,
        normalize_urls=config.normalize_urls,
        url_replacement=config.url_replacement,
    )

    # 2. Exact Duplicate Detection
    _notify(22, "Detecting exact duplicates via SHA-256...")
    if config.detect_exact_duplicates:
        working, exact_stats = detect_exact_duplicates(working, text_col="cleaned_text")
    else:
        working["text_hash"] = ""
        working["exact_dup_group_id"] = ""
        working["exact_dup_representative_id"] = ""
        working["is_exact_duplicate"] = False
        exact_stats = {"exact_duplicate_groups": 0, "exact_duplicate_records": 0}
    stage_stats["exact_duplicates"] = exact_stats

    # 3. Near-Duplicate Detection
    _notify(38, "Computing embeddings and detecting near-duplicates...")
    embeddings: Optional[np.ndarray] = None
    if config.detect_near_duplicates:
        working, near_stats, embeddings = detect_near_duplicates(
            working,
            text_col="cleaned_text",
            near_dup_threshold=config.near_dup_threshold,
            useful_similar_low_threshold=config.useful_similar_low_threshold,
            model_name=config.embedding_model_name,
            batch_size=config.embedding_batch_size,
            offline_mode=offline_mode,
            precomputed_embeddings=cached_embeddings,
        )
        if near_stats.get("warning"):
            warnings.append(str(near_stats["warning"]))
    else:
        working["is_near_duplicate"] = False
        working["is_semantically_similar_useful"] = False
        working["near_dup_group_id"] = ""
        working["near_dup_representative_id"] = ""
        working["near_dup_similarity"] = 0.0
        working["similarity_method"] = "disabled"
        near_stats = {"method": "disabled", "near_duplicate_groups": 0, "near_duplicate_records": 0}
    stage_stats["near_duplicates"] = near_stats

    # 4. Language Detection
    _notify(55, "Detecting record languages...")
    working, lang_stats = detect_languages_dataframe(
        working,
        text_col="cleaned_text",
        target_language=config.target_language,
        allow_multiple_languages=config.allow_multiple_languages,
        allowed_languages=config.allowed_languages,
        min_confidence=config.min_language_confidence,
    )
    stage_stats["language"] = lang_stats

    # 5. Length Filtering
    _notify(65, "Evaluating text lengths and token counts...")
    working, len_stats = apply_length_filter(
        working,
        text_col="cleaned_text",
        min_chars=config.min_chars,
        max_chars=config.max_chars,
        min_words=config.min_words,
        max_words=config.max_words,
    )
    stage_stats["length"] = len_stats

    # 6. Toxicity Detection
    _notify(75, "Running toxicity classification...")
    working, tox_stats = detect_toxicity_dataframe(
        working,
        text_col="cleaned_text",
        toxicity_threshold=config.toxicity_threshold,
        review_threshold=config.toxicity_review_threshold,
        batch_size=config.toxicity_batch_size,
        offline_mode=offline_mode,
    )
    if tox_stats.get("warning"):
        warnings.append(str(tox_stats["warning"]))
    stage_stats["toxicity"] = tox_stats

    # 7. Bonus A: PII Detection & Optional Redaction
    _notify(85, "Scanning for PII patterns...")
    if config.enable_pii_detection:
        working, pii_stats = apply_pii_detection(working, text_col="cleaned_text", redact=config.redact_pii)
    else:
        working["pii_detected"] = False
        working["pii_types"] = ""
        working["pii_count"] = 0
        pii_stats = {"records_with_pii": 0, "total_pii_matches": 0, "redacted": False}
    stage_stats["pii"] = pii_stats

    # 8. Bonus B: Optional Domain Relevance
    if config.enable_domain_relevance:
        _notify(90, f"Scoring relevance to domain '{config.target_domain}'...")
        working, dom_stats = score_domain_relevance(
            working,
            target_domain=config.target_domain,
            custom_description=config.custom_domain_description,
            text_col="cleaned_text",
            model_name=config.embedding_model_name,
            offline_mode=offline_mode,
            precomputed_embeddings=embeddings,
        )
        stage_stats["domain_relevance"] = dom_stats
    else:
        working["domain_relevance_score"] = 0.0
        working["domain_relevance_method"] = "disabled"

    # 9. Explainable Quality Scoring & Decisions
    _notify(95, "Computing explainable quality scores and final decisions...")
    working, score_stats = score_and_decide_dataframe(working, config)
    stage_stats["quality_scoring"] = score_stats

    duration = time.perf_counter() - start_time
    curated_df = working[working["final_decision"] == "Keep"].copy().reset_index(drop=True)
    report_card = build_report_card(working, stage_stats, duration)

    _notify(100, "Curation pipeline complete.")
    logger.info(
        "Completed curation for '%s' in %.2fs (kept=%d/%d, avg_score=%.2f)",
        dataset_name,
        duration,
        report_card["curated_record_count"],
        report_card["original_record_count"],
        report_card["curated_avg_quality_score"],
    )
    return CurationResult(
        dataset_name=dataset_name,
        processed_df=working,
        curated_df=curated_df,
        report_card=report_card,
        embeddings=embeddings,
        warnings=warnings,
        duration_seconds=duration,
    )
