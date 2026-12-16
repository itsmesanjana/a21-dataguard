"""Curation Pipeline configuration and execution page."""

from __future__ import annotations

import streamlit as st

from config.settings import DOMAIN_DESCRIPTIONS, SUPPORTED_LANGUAGES, PipelineConfig
from core.curation_pipeline import run_curation_pipeline
from ui.components import empty_state, metric_card, page_header, pipeline_step_row, section_header

cfg: PipelineConfig = st.session_state["pipeline_config"]
raw_df = st.session_state.get("raw_df")
meta = st.session_state.get("dataset_meta") or {}
db = st.session_state["db"]
res = st.session_state.get("curation_result")

page_header(
    "Curation Pipeline",
    "Configure pipeline stages, monitor execution progress, and generate explainable quality decisions.",
    badge=f"{len(raw_df):,} records staged" if raw_df is not None else "No Dataset",
    badge_tone="info" if raw_df is not None else "neutral",
)

if raw_df is None:
    empty_state(
        "No dataset loaded in session",
        "Upload a CSV, JSON, or TXT dataset or load the synthetic sample corpus before running the curation pipeline.",
        icon="📂",
    )
    if st.button("Go to Upload Dataset", type="primary"):
        st.switch_page("pages/upload_dataset.py")
    st.stop()

with st.expander("Pipeline Thresholds & Scoring Configuration", expanded=res is None):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Language & Length**")
        lang_codes = list(SUPPORTED_LANGUAGES.keys())
        target_lang = st.selectbox(
            "Target Language",
            options=lang_codes,
            index=lang_codes.index(cfg.target_language) if cfg.target_language in lang_codes else 0,
            format_func=lambda k: f"{SUPPORTED_LANGUAGES[k]} ({k})",
        )
        allow_multi = st.checkbox("Allow Multiple Languages", value=cfg.allow_multiple_languages)
        allowed_langs = st.multiselect(
            "Allowed Languages (if multi-language)",
            options=lang_codes,
            default=cfg.allowed_languages if cfg.allowed_languages else [target_lang],
            disabled=not allow_multi,
        )
        min_words = st.number_input("Minimum Words", min_value=1, max_value=200, value=int(cfg.min_words))
        max_words = st.number_input("Maximum Words", min_value=20, max_value=5000, value=int(cfg.max_words))

    with c2:
        st.markdown("**Deduplication & Toxicity**")
        detect_exact = st.checkbox("Detect Exact Duplicates (SHA-256)", value=cfg.detect_exact_duplicates)
        detect_near = st.checkbox("Detect Near-Duplicates (Embeddings)", value=cfg.detect_near_duplicates)
        near_thresh = st.slider("Near-Duplicate Similarity Threshold", 0.70, 0.99, float(cfg.near_dup_threshold), 0.01)
        tox_thresh = st.slider("Toxicity Reject Threshold", 0.10, 0.95, float(cfg.toxicity_threshold), 0.05)
        keep_thresh = st.slider("Minimum Score to Keep", 40.0, 95.0, float(cfg.keep_score_threshold), 1.0)

    with c3:
        st.markdown("**Preprocessing, PII & Domain**")
        remove_html = st.checkbox("Strip HTML Tags", value=cfg.remove_html)
        normalize_urls = st.checkbox("Normalize URLs to [URL]", value=cfg.normalize_urls)
        enable_pii = st.checkbox("Detect PII (Email, Phone, SSN, IP)", value=cfg.enable_pii_detection)
        redact_pii = st.checkbox("Redact Detected PII", value=cfg.redact_pii, disabled=not enable_pii)
        enable_domain = st.checkbox("Enable Domain Relevance Scoring", value=cfg.enable_domain_relevance)
        domain_opts = list(DOMAIN_DESCRIPTIONS.keys())
        target_domain = st.selectbox(
            "Target Domain",
            options=domain_opts,
            index=domain_opts.index(cfg.target_domain) if cfg.target_domain in domain_opts else 0,
            disabled=not enable_domain,
        )

    st.markdown("**Quality Score Component Weights** *(automatically normalized to 100%)*")
    w_cols = st.columns(6)
    w_lang = w_cols[0].number_input("Language", 0.0, 100.0, float(cfg.weights.language_suitability), 1.0)
    w_len = w_cols[1].number_input("Length", 0.0, 100.0, float(cfg.weights.length_suitability), 1.0)
    w_comp = w_cols[2].number_input("Completeness", 0.0, 100.0, float(cfg.weights.content_completeness), 1.0)
    w_read = w_cols[3].number_input("Readability", 0.0, 100.0, float(cfg.weights.readability), 1.0)
    w_tox = w_cols[4].number_input("Toxicity Safety", 0.0, 100.0, float(cfg.weights.toxicity_safety), 1.0)
    w_uniq = w_cols[5].number_input("Uniqueness", 0.0, 100.0, float(cfg.weights.uniqueness), 1.0)

cfg.target_language = target_lang
cfg.allow_multiple_languages = allow_multi
cfg.allowed_languages = allowed_langs or [target_lang]
cfg.min_words = int(min_words)
cfg.max_words = int(max_words)
cfg.detect_exact_duplicates = detect_exact
cfg.detect_near_duplicates = detect_near
cfg.near_dup_threshold = float(near_thresh)
cfg.toxicity_threshold = float(tox_thresh)
cfg.keep_score_threshold = float(keep_thresh)
cfg.remove_html = remove_html
cfg.normalize_urls = normalize_urls
cfg.enable_pii_detection = enable_pii
cfg.redact_pii = redact_pii
cfg.enable_domain_relevance = enable_domain
cfg.target_domain = target_domain
cfg.weights.language_suitability = float(w_lang)
cfg.weights.length_suitability = float(w_len)
cfg.weights.content_completeness = float(w_comp)
cfg.weights.readability = float(w_read)
cfg.weights.toxicity_safety = float(w_tox)
cfg.weights.uniqueness = float(w_uniq)
st.session_state["pipeline_config"] = cfg

run_col1, run_col2 = st.columns([2, 1])
with run_col1:
    if len(raw_df) <= 1:
        max_rows_to_run = len(raw_df)
        st.caption(f"Records to Process: {max_rows_to_run}")
    else:
        max_rows_to_run = st.slider(
            "Records to Process (full dataset or faster subset)",
            min_value=1,
            max_value=len(raw_df),
            value=len(raw_df),
            step=50 if len(raw_df) >= 100 else 1,
        )
with run_col2:
    offline_toggle = st.checkbox(
        "Offline Fallback Mode (TF-IDF + Heuristic)",
        value=bool(st.session_state.get("offline_mode", False)),
        help="Skips Hugging Face model inference and explicitly labels fallback methods.",
    )
    st.session_state["offline_mode"] = offline_toggle

start_clicked = st.button("Start Curation", type="primary", use_container_width=True)

if start_clicked:
    progress_bar = st.progress(0, text="Initializing pipeline...")
    status_text = st.empty()

    def _on_progress(pct: int, msg: str) -> None:
        progress_bar.progress(pct, text=f"{pct}% — {msg}")
        status_text.caption(msg)

    subset_df = raw_df.head(max_rows_to_run).copy()
    result = run_curation_pipeline(
        subset_df,
        cfg,
        dataset_name=str(meta.get("dataset_name", "dataset")),
        progress_callback=_on_progress,
        offline_mode=offline_toggle,
    )
    st.session_state["curation_result"] = result
    st.session_state["benchmark_comparison"] = None

    ds_id = st.session_state.get("current_dataset_id") or db.register_dataset(
        name=result.dataset_name,
        filename=str(meta.get("filename", "dataset.csv")),
        text_column=str(meta.get("text_column", "text")),
        total_records=len(subset_df),
        is_synthetic=bool(meta.get("is_synthetic", False)),
    )
    run_id = db.save_processing_run(
        dataset_id=ds_id,
        dataset_name=result.dataset_name,
        config_dict=cfg.to_dict(),
        report_card=result.report_card,
        processed_df=result.processed_df,
    )
    st.session_state["current_run_id"] = run_id
    res = result

    for w in result.warnings:
        st.warning(w)
    st.success(
        f"Curation complete in {result.duration_seconds:.2f}s (Run ID: `{run_id}`). "
        f"Kept {result.report_card['curated_record_count']:,} / {result.report_card['original_record_count']:,} records."
    )

section_header("Pipeline Stages", "Execution status across all 9 curation stages.")
if res is not None:
    rc = res.report_card
    st_stats = rc.get("stage_stats", {})
    near_info = st_stats.get("near_duplicates", {})
    tox_info = st_stats.get("toxicity", {})

    near_status = "Disabled" if not cfg.detect_near_duplicates else (
        "Fallback" if near_info.get("method") == "lexical_tfidf_fallback" else "Completed"
    )
    tox_status = "Fallback" if tox_info.get("source") == "heuristic_keyword_fallback" else "Completed"

    stages = [
        (1, "Dataset Ingestion", "Completed", f"{rc['original_record_count']:,} records loaded"),
        (2, "Text Preprocessing", "Completed", f"{rc['empty_records']} empty records flagged"),
        (3, "Exact Duplicate Detection", "Completed" if cfg.detect_exact_duplicates else "Disabled", f"{rc['exact_duplicates_detected']} duplicates"),
        (4, "Near-Duplicate Detection", near_status, f"{rc['near_duplicates_detected']} near-dups ({near_info.get('method', 'none')})"),
        (5, "Language Detection", "Completed", f"{rc['language_mismatches']} mismatches"),
        (6, "Length Validation", "Completed", f"{st_stats.get('length', {}).get('too_short_count', 0)} short, {st_stats.get('length', {}).get('too_long_count', 0)} long"),
        (7, "Toxicity Detection", tox_status, f"{rc['toxic_records_flagged']} toxic ({tox_info.get('source', 'none')})"),
        (8, "Quality Scoring", "Completed", f"Raw avg {rc['raw_avg_quality_score']:.1f} -> Curated avg {rc['curated_avg_quality_score']:.1f}"),
        (9, "Final Curation", "Completed", f"{rc['curated_record_count']:,} Keep · {rc['review_record_count']:,} Review · {rc['rejected_record_count']:,} Reject"),
    ]
else:
    stages = [
        (1, "Dataset Ingestion", "Completed", f"{len(raw_df):,} records staged"),
        (2, "Text Preprocessing", "Pending", ""),
        (3, "Exact Duplicate Detection", "Pending" if cfg.detect_exact_duplicates else "Disabled", ""),
        (4, "Near-Duplicate Detection", "Pending" if cfg.detect_near_duplicates else "Disabled", ""),
        (5, "Language Detection", "Pending", ""),
        (6, "Length Validation", "Pending", ""),
        (7, "Toxicity Detection", "Pending", ""),
        (8, "Quality Scoring", "Pending", ""),
        (9, "Final Curation", "Pending", ""),
    ]

for num, name, status, detail in stages:
    pipeline_step_row(num, name, status=status, detail=detail)

if res is not None:
    rc = res.report_card
    section_header("Completion Summary", f"Processed in {rc['duration_seconds']:.2f} seconds.")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        metric_card("Kept", f"{rc['curated_record_count']:,}", explanation=f"{rc['retention_percentage']:.1f}% retained", icon="✅")
    with s2:
        metric_card("Review", f"{rc['review_record_count']:,}", explanation="Human audit queue", icon="🔎")
    with s3:
        metric_card("Rejected", f"{rc['rejected_record_count']:,}", explanation="Excluded records", icon="🚫")
    with s4:
        metric_card("Curated Avg Score", f"{rc['curated_avg_quality_score']:.2f}", explanation="0–100 scale", icon="⭐")

    with st.expander("Technical Pipeline Details & Stage Metrics", expanded=False):
        st.json(rc.get("stage_stats", {}))

    n1, n2, n3 = st.columns(3)
    with n1:
        if st.button("Open Record Inspector", use_container_width=True):
            st.switch_page("pages/record_inspector.py")
    with n2:
        if st.button("View Quality Report", use_container_width=True):
            st.switch_page("pages/quality_report.py")
    with n3:
        if st.button("Run Benchmark Lab", type="primary", use_container_width=True):
            st.switch_page("pages/benchmark_lab.py")
