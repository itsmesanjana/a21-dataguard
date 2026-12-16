"""Overview Dashboard page for A21 DataGuard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import get_settings
from core.ingestion import load_raw_dataset, prepare_ingested_dataframe
from ui.charts import (
    chart_decision_breakdown,
    chart_duplicate_summary,
    chart_language_distribution,
    chart_quality_category_distribution,
    chart_quality_histogram,
)
from ui.components import empty_state, metric_card, page_header, section_header, status_badge
from ui.theme import render_html, safe_text

settings = get_settings()
db = st.session_state["db"]
curation_result = st.session_state.get("curation_result")
raw_df = st.session_state.get("raw_df")
meta = st.session_state.get("dataset_meta") or {}
runs = db.list_processing_runs(limit=10)

if curation_result is not None:
    ds_status = f"Curated: {curation_result.dataset_name}"
    badge_tone = "success"
elif raw_df is not None:
    ds_status = f"Loaded: {meta.get('dataset_name', 'Dataset')} (Not Yet Curated)"
    badge_tone = "info"
else:
    ds_status = "No Active Session Dataset"
    badge_tone = "neutral"

page_header(
    "Welcome to A21 DataGuard",
    "Clean, evaluate and improve your training datasets with explainable AI-powered quality analysis.",
    badge=ds_status,
    badge_tone=badge_tone,
)

# Status bar + primary actions
last_time = runs[0]["created_at"] if runs else "None recorded"
action_col1, action_col2, action_col3 = st.columns([2.2, 1, 1])
with action_col1:
    render_html(
        f'<div class="a21-card" style="padding:0.7rem 1rem;margin-bottom:0;">'
        f'<span style="font-size:0.84rem;color:var(--a21-muted);">Session Status: </span>'
        f'{status_badge(ds_status, tone=badge_tone)}'
        f'<span style="font-size:0.82rem;color:var(--a21-muted);margin-left:12px;">'
        f'Last Run (SQLite): <strong>{safe_text(last_time)}</strong></span>'
        f'</div>'
    )
with action_col2:
    if st.button("Upload Dataset", type="primary" if raw_df is None else "secondary", use_container_width=True):
        st.switch_page("pages/upload_dataset.py")
with action_col3:
    if st.button(
        "Run Curation",
        type="primary" if raw_df is not None else "secondary",
        disabled=raw_df is None,
        use_container_width=True,
    ):
        st.switch_page("pages/curation_pipeline.py")

st.write("")

if curation_result is not None:
    rc = curation_result.report_card
    df = curation_result.processed_df

    # Genuine historical comparison if a previous run exists
    prev_run = runs[1] if len(runs) > 1 else None
    score_delta_text = f"{rc['curated_avg_quality_score'] - rc['raw_avg_quality_score']:+.1f} vs raw"
    score_delta_pos = rc["curated_avg_quality_score"] >= rc["raw_avg_quality_score"]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        metric_card(
            "Total Records",
            f"{rc['original_record_count']:,}",
            explanation="Ingested in current run",
            icon="📄",
            delta_text=(f"{rc['original_record_count'] - prev_run['original_count']:+,} vs prior run" if prev_run else None),
            delta_positive=True if prev_run and rc["original_record_count"] >= prev_run["original_count"] else None,
        )
    with k2:
        metric_card(
            "Curated Records",
            f"{rc['curated_record_count']:,}",
            explanation="Approved (Keep)",
            icon="✅",
            delta_text=f"{rc['retention_percentage']:.1f}% retained",
            delta_positive=True,
        )
    with k3:
        metric_card(
            "Records Requiring Review",
            f"{rc['review_record_count']:,}",
            explanation="Borderline or PII flagged",
            icon="🔎",
        )
    with k4:
        metric_card(
            "Rejected Records",
            f"{rc['rejected_record_count']:,}",
            explanation="Duplicates, toxic, or invalid",
            icon="🚫",
            delta_text=f"-{rc['removal_percentage']:.1f}% removed",
            delta_positive=False,
        )
    with k5:
        metric_card(
            "Average Quality Score",
            f"{rc['curated_avg_quality_score']:.1f}",
            explanation="Out of 100 (curated)",
            icon="⭐",
            delta_text=score_delta_text,
            delta_positive=score_delta_pos,
        )

    section_header("Quality & Curation Analytics", "Live metrics computed from the current curation run.")
    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(chart_quality_category_distribution(df), use_container_width=True)
        st.plotly_chart(chart_duplicate_summary(rc), use_container_width=True)
    with c_right:
        st.plotly_chart(chart_decision_breakdown(df), use_container_width=True)
        st.plotly_chart(chart_language_distribution(df), use_container_width=True)

    st.plotly_chart(chart_quality_histogram(df), use_container_width=True)

else:
    if raw_df is not None:
        empty_state(
            f"Dataset '{meta.get('dataset_name', 'Dataset')}' is loaded ({len(raw_df):,} records)",
            "Your dataset is staged in the current session. Click 'Run Curation' above or open Curation Pipeline to configure filters and score your records.",
            icon="⚙️",
        )
    else:
        empty_state(
            "Your workspace is ready.",
            "No dataset has been processed in this session yet. Upload a CSV, JSON, or TXT file, or load the built-in 5,200-record synthetic corpus to get started.",
            icon="🛡️",
        )
        e1, e2, e3 = st.columns([1, 1.2, 1.2])
        with e2:
            if st.button("Upload Custom Dataset", type="primary", use_container_width=True):
                st.switch_page("pages/upload_dataset.py")
        with e3:
            if st.button("Load Sample Dataset (5,200 records)", use_container_width=True):
                sample_csv = settings.sample_dir / "sample_training_data.csv"
                raw_loaded, file_meta = load_raw_dataset(sample_csv, filename=sample_csv.name, max_mb=settings.max_upload_mb)
                prep_df, prep_meta = prepare_ingested_dataframe(
                    raw_loaded, text_column="text", dataset_name="A21 Synthetic AI-ML Corpus"
                )
                ds_id = db.register_dataset(
                    name="A21 Synthetic AI-ML Corpus",
                    filename=sample_csv.name,
                    text_column="text",
                    total_records=len(prep_df),
                    size_bytes=file_meta["size_bytes"],
                    is_synthetic=True,
                )
                st.session_state["raw_df"] = prep_df
                st.session_state["dataset_meta"] = {**file_meta, **prep_meta, "is_synthetic": True}
                st.session_state["current_dataset_id"] = ds_id
                st.session_state["curation_result"] = None
                st.session_state["benchmark_comparison"] = None
                st.rerun()

section_header(
    "Recent Processing History (SQLite)",
    "Historical runs persisted on disk across sessions (separate from your active session workspace).",
)
if runs:
    hist_df = pd.DataFrame(
        [
            {
                "Run ID": r["run_id"],
                "Dataset": r["dataset_name"],
                "Original": r["original_count"],
                "Curated": r["curated_count"],
                "Review": r["review_count"],
                "Rejected": r["rejected_count"],
                "Curated Avg Score": round(r["avg_quality_score"], 2),
                "Duration (s)": round(r["duration_seconds"], 2),
                "Timestamp (UTC)": r["created_at"],
            }
            for r in runs
        ]
    )
    st.dataframe(hist_df, use_container_width=True, hide_index=True)
else:
    st.caption("No historical runs found in the local SQLite database yet.")
