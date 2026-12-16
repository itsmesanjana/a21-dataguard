"""Quality Report Card and Export page."""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from config.settings import get_settings
from ui.charts import (
    chart_before_after_comparison,
    chart_decision_breakdown,
    chart_language_distribution,
    chart_quality_histogram,
    chart_reason_breakdown,
)
from ui.components import empty_state, metric_card, page_header, section_header
from utils.exporters import create_versioned_export_bundle, export_report_csv, export_report_pdf

result = st.session_state.get("curation_result")

page_header(
    "Quality Report",
    "Before-versus-after dataset quality report card with interactive charts and CSV, JSON, and PDF exports.",
    badge="Report Card",
    badge_tone="success" if result is not None else "neutral",
)

if result is None:
    empty_state(
        "No quality report available",
        "Run the Curation Pipeline first to compute before-and-after metrics and export your curated dataset.",
        icon="📊",
    )
    if st.button("Go to Curation Pipeline", type="primary"):
        st.switch_page("pages/curation_pipeline.py")
    st.stop()

settings = get_settings()
db = st.session_state["db"]
cfg = st.session_state["pipeline_config"]
rc = result.report_card
df = result.processed_df

section_header("Executive Summary", f"Dataset: {result.dataset_name}")
r1 = st.columns(5)
with r1[0]:
    metric_card("Original Records", f"{rc['original_record_count']:,}", explanation="Raw input count", icon="📄")
with r1[1]:
    metric_card(
        "Curated Records",
        f"{rc['curated_record_count']:,}",
        explanation="Kept for training",
        icon="✅",
        delta_text=f"{rc['retention_percentage']:.1f}% retained",
        delta_positive=True,
    )
with r1[2]:
    metric_card("Review Queue", f"{rc['review_record_count']:,}", explanation="Needs human check", icon="🔎")
with r1[3]:
    metric_card(
        "Removed / Rejected",
        f"{rc['rejected_record_count']:,}",
        explanation="Filtered out",
        icon="🚫",
        delta_text=f"-{rc['removal_percentage']:.1f}%",
        delta_positive=False,
    )
with r1[4]:
    metric_card(
        "Curated Avg Score",
        f"{rc['curated_avg_quality_score']:.2f}",
        explanation=f"Raw avg: {rc['raw_avg_quality_score']:.2f}",
        icon="⭐",
        delta_text=f"{rc['curated_avg_quality_score'] - rc['raw_avg_quality_score']:+.2f} vs raw",
        delta_positive=rc["curated_avg_quality_score"] >= rc["raw_avg_quality_score"],
    )

st.write("")
r2 = st.columns(5)
with r2[0]:
    metric_card("Exact Duplicates", f"{rc['exact_duplicates_detected']:,}", explanation="SHA-256 matches", icon="🔁")
with r2[1]:
    metric_card("Near-Duplicates", f"{rc['near_duplicates_detected']:,}", explanation="Similarity matches", icon="🧩")
with r2[2]:
    metric_card("Empty Records", f"{rc['empty_records']:,}", explanation="Blank after clean", icon="⬜")
with r2[3]:
    metric_card("Language Mismatches", f"{rc['language_mismatches']:,}", explanation="Off-target language", icon="🌐")
with r2[4]:
    tox_avg = rc.get("stage_stats", {}).get("toxicity", {}).get("avg_toxicity", 0.0)
    metric_card("Toxic Flagged", f"{rc['toxic_records_flagged']:,}", explanation=f"Mean tox: {tox_avg:.3f}", icon="🛡️")

section_header("Visual Analytics", "Comparisons computed directly from processed records.")
c_left, c_right = st.columns(2)
with c_left:
    st.plotly_chart(chart_before_after_comparison(rc), use_container_width=True)
    st.plotly_chart(chart_quality_histogram(df), use_container_width=True)
with c_right:
    st.plotly_chart(chart_decision_breakdown(df), use_container_width=True)
    st.plotly_chart(chart_reason_breakdown(rc), use_container_width=True)

st.plotly_chart(chart_language_distribution(df), use_container_width=True)

with st.expander("Detailed Issue & Removal Table", expanded=False):
    breakdown_rows = [{"Category / Flag": k, "Record Count": v} for k, v in (rc.get("reason_breakdown") or {}).items()]
    st.dataframe(pd.DataFrame(breakdown_rows), use_container_width=True, hide_index=True)

st.divider()
section_header("Export Curated Dataset & Report Card", "Download artifacts or save a versioned snapshot to SQLite.")

curated_csv_bytes = result.curated_df.to_csv(index=False).encode("utf-8")
curated_json_bytes = json.dumps(result.curated_df.to_dict(orient="records"), indent=2, default=str).encode("utf-8")
report_json_bytes = json.dumps({"report_card": rc, "config": cfg.to_dict()}, indent=2, default=str).encode("utf-8")

rep_csv_path = export_report_csv(rc, settings.exports_dir, "latest_report_card.csv")
rep_pdf_path = export_report_pdf(rc, result.dataset_name, settings.exports_dir, "latest_report_card.pdf")

d1, d2, d3, d4, d5 = st.columns(5)
d1.download_button("Curated CSV", data=curated_csv_bytes, file_name="curated_dataset.csv", mime="text/csv", use_container_width=True)
d2.download_button("Curated JSON", data=curated_json_bytes, file_name="curated_dataset.json", mime="application/json", use_container_width=True)
d3.download_button("Report CSV", data=rep_csv_path.read_bytes(), file_name="quality_report.csv", mime="text/csv", use_container_width=True)
d4.download_button("Report JSON", data=report_json_bytes, file_name="quality_report.json", mime="application/json", use_container_width=True)
d5.download_button("Report PDF", data=rep_pdf_path.read_bytes(), file_name="quality_report.pdf", mime="application/pdf", use_container_width=True)

st.write("")
if st.button("Save Versioned Export Snapshot to History", type="primary"):
    bundle = create_versioned_export_bundle(
        dataset_name=result.dataset_name,
        curated_df=result.curated_df,
        report_card=rc,
        config_dict=cfg.to_dict(),
        export_dir=settings.exports_dir,
    )
    run_id = st.session_state.get("current_run_id") or "UNTRACKED"
    ver_id = db.save_export_version(
        run_id=run_id,
        dataset_name=result.dataset_name,
        raw_count=rc["original_record_count"],
        curated_count=rc["curated_record_count"],
        curated_csv_path=str(bundle["curated_csv"]),
        curated_json_path=str(bundle["curated_json"]),
        report_json_path=str(bundle["report_json"]),
        report_pdf_path=str(bundle["report_pdf"]),
        config_dict=cfg.to_dict(),
        summary_dict=rc,
    )
    st.success(f"Saved versioned export `{ver_id}`! View and download it anytime in **Dataset Versions**.")
