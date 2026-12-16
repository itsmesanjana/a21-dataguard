"""Dataset Upload & Sample Loader page."""

from __future__ import annotations

import json
import streamlit as st

from config.settings import get_settings
from core.ingestion import detect_text_column, load_raw_dataset, prepare_ingested_dataframe
from ui.components import metric_card, page_header, section_header, status_badge
from ui.theme import render_html, safe_text
from utils.validators import ValidationError

settings = get_settings()
db = st.session_state["db"]

page_header(
    "Upload Dataset",
    "Ingest CSV, JSON, JSONL, or TXT datasets with schema validation, or load the 5,200-record synthetic corpus.",
    badge="Data Ingestion",
    badge_tone="info",
)

tab_upload, tab_sample = st.tabs(["Upload Custom Dataset", "Built-in Synthetic Sample (5,200 Records)"])

with tab_upload:
    section_header("Upload File", "Drag and drop a CSV, JSON, or TXT file (up to 50 MB).")
    uploaded = st.file_uploader(
        "Choose a dataset file",
        type=["csv", "json", "txt"],
        help="Uploaded files are treated as untrusted input and validated before processing.",
    )
    if uploaded is not None:
        try:
            raw_df, file_meta = load_raw_dataset(uploaded, filename=uploaded.name, max_mb=settings.max_upload_mb)
            detected_col = detect_text_column(raw_df)
            cols = [str(c) for c in raw_df.columns]
            default_idx = cols.index(detected_col) if detected_col in cols else 0

            size_kb = file_meta["size_bytes"] / 1024.0
            render_html(
                f'<div class="a21-card">'
                f'{status_badge("Validation Passed", tone="success")} '
                f'<span style="margin-left:8px;font-size:0.88rem;">'
                f'<strong>{safe_text(file_meta["filename"])}</strong> · '
                f'{file_meta["raw_row_count"]:,} rows · {len(cols)} columns · {size_kb:.1f} KB'
                f'</span>'
                f'</div>'
            )

            col1, col2 = st.columns([1.5, 1])
            with col1:
                selected_col = st.selectbox("Primary Text Column", options=cols, index=default_idx)
            with col2:
                dataset_name = st.text_input("Dataset Label", value=uploaded.name)

            with st.expander("Preview Uploaded File (First 10 Rows)", expanded=True):
                st.dataframe(raw_df.head(10), use_container_width=True, hide_index=True)

            if st.button("Load & Prepare Dataset", type="primary"):
                prep_df, prep_meta = prepare_ingested_dataframe(raw_df, text_column=selected_col, dataset_name=dataset_name)
                ds_id = db.register_dataset(
                    name=dataset_name,
                    filename=uploaded.name,
                    text_column=selected_col,
                    total_records=len(prep_df),
                    size_bytes=file_meta["size_bytes"],
                    is_synthetic=False,
                )
                st.session_state["raw_df"] = prep_df
                st.session_state["dataset_meta"] = {**file_meta, **prep_meta, "is_synthetic": False}
                st.session_state["current_dataset_id"] = ds_id
                st.session_state["curation_result"] = None
                st.session_state["benchmark_comparison"] = None
                st.success(f"Prepared {len(prep_df):,} records from '{uploaded.name}' (text column: '{selected_col}').")
        except ValidationError as exc:
            st.error(f"Validation Error: {exc}")
        except Exception as exc:
            st.error(f"Failed to load dataset: {exc}")

with tab_sample:
    sample_csv = settings.sample_dir / "sample_training_data.csv"
    sample_meta_path = settings.sample_dir / "sample_metadata.json"

    st.warning(
        "**Synthetic Data Disclosure:** This 5,200-record dataset is 100% synthetically generated "
        "for educational/AI-ML demonstration. It is NOT a real-world public dataset. It intentionally "
        "contains planted exact duplicates, near-duplicates, empty records, noisy HTML/URLs, very short/long "
        "records, toxic examples, non-English records, and synthetic PII."
    )

    if sample_meta_path.exists():
        meta_json = json.loads(sample_meta_path.read_text(encoding="utf-8"))
        with st.expander("Planted Defect Breakdown", expanded=False):
            st.json(meta_json.get("planted_distribution", {}))

    if st.button("Load Synthetic Sample Dataset (5,200 records)", type="primary"):
        try:
            raw_df, file_meta = load_raw_dataset(sample_csv, filename=sample_csv.name, max_mb=settings.max_upload_mb)
            prep_df, prep_meta = prepare_ingested_dataframe(
                raw_df, text_column="text", dataset_name="A21 Synthetic AI-ML Corpus"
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
            st.success(f"Loaded {len(prep_df):,} synthetic sample records.")
        except Exception as exc:
            st.error(f"Could not load sample dataset: {exc}")

if st.session_state.get("raw_df") is not None:
    st.divider()
    active_df = st.session_state["raw_df"]
    active_meta = st.session_state.get("dataset_meta") or {}

    section_header(
        "Active Session Dataset Summary",
        f"Prepared and ready for curation: {active_meta.get('dataset_name', 'dataset')}",
    )
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_card("Total Records", f"{len(active_df):,}", explanation="Prepared rows", icon="📄")
    with m2:
        metric_card("Text Column", str(active_meta.get("text_column", "text")), explanation="Selected source", icon="📝")
    with m3:
        metric_card("Missing Values", f"{active_meta.get('missing_values', 0):,}", explanation="Handled safely", icon="⚠️")
    with m4:
        metric_card("Columns", str(len(active_df.columns)), explanation="Schema width", icon="📊")

    st.write("")
    if st.button("Proceed to Curation Pipeline", type="primary"):
        st.switch_page("pages/curation_pipeline.py")

    section_header("Dataset Preview (First 25 Records)")
    preview_cols = [c for c in ["record_id", "original_text", "planted_type"] if c in active_df.columns]
    if not preview_cols:
        preview_cols = list(active_df.columns[:5])
    st.dataframe(active_df[preview_cols].head(25), use_container_width=True, hide_index=True)
