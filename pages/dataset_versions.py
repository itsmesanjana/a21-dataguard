"""Dataset Versions & Export History page."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from ui.components import empty_state, page_header, section_header

db = st.session_state["db"]
versions = db.list_export_versions(limit=50)

page_header(
    "Dataset Versions",
    "Browse persisted dataset snapshots, quality scores, and download versioned CSV, JSON, and PDF exports.",
    badge=f"{len(versions)} versions",
    badge_tone="info" if versions else "neutral",
)

if not versions:
    empty_state(
        "No versioned exports saved yet",
        "Run the Curation Pipeline and click 'Save Versioned Export Snapshot to History' on the Quality Report page.",
        icon="🗂️",
    )
    if st.button("Go to Quality Report", type="primary"):
        st.switch_page("pages/quality_report.py")
    st.stop()


def _export_status(v: dict) -> str:
    avail = []
    for label, key in [("CSV", "curated_csv_path"), ("JSON", "curated_json_path"), ("PDF", "report_pdf_path")]:
        p = Path(v.get(key, ""))
        if p.exists() and p.is_file():
            avail.append(label)
    return ", ".join(avail) if avail else "Missing files"


summary_rows = [
    {
        "Version ID": v["version_id"],
        "Run ID": v["run_id"],
        "Source Dataset": v["dataset_name"],
        "Raw Records": v["raw_count"],
        "Curated Records": v["curated_count"],
        "Avg Quality Score": round(float(v.get("summary", {}).get("curated_avg_quality_score", 0.0)), 2),
        "Exports Available": _export_status(v),
        "Created (UTC)": v["created_at"],
    }
    for v in versions
]
st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

section_header("Download Version Artifacts")
selected_vid = st.selectbox("Select Version", options=[v["version_id"] for v in versions])
sel = next(v for v in versions if v["version_id"] == selected_vid)

b1, b2, b3, b4 = st.columns(4)
for col, label, key, mime in [
    (b1, "Download Curated CSV", "curated_csv_path", "text/csv"),
    (b2, "Download Curated JSON", "curated_json_path", "application/json"),
    (b3, "Download Report JSON", "report_json_path", "application/json"),
    (b4, "Download Report PDF", "report_pdf_path", "application/pdf"),
]:
    p = Path(sel.get(key, ""))
    if p.exists() and p.is_file():
        col.download_button(label, data=p.read_bytes(), file_name=p.name, mime=mime, use_container_width=True)
    else:
        col.button(f"{label} (Unavailable)", disabled=True, use_container_width=True)

with st.expander("Configuration Snapshot", expanded=False):
    st.json(sel["config"])
