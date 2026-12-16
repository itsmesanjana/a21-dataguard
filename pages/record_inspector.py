"""Record Inspector & Human Review Override page."""

from __future__ import annotations

import math
import pandas as pd
import streamlit as st

from core.curation_pipeline import build_report_card
from ui.components import empty_state, page_header, section_header, status_badge
from ui.theme import render_html, safe_text

result = st.session_state.get("curation_result")

page_header(
    "Record Inspector",
    "Search, filter, sort, and paginate records; inspect component scores and apply human overrides.",
    badge="Audit & Review",
    badge_tone="info",
)

if result is None:
    empty_state(
        "No curated records to inspect",
        "Run the Curation Pipeline first to inspect per-record quality scores, duplicate groups, and explanations.",
        icon="🔍",
    )
    if st.button("Go to Curation Pipeline", type="primary"):
        st.switch_page("pages/curation_pipeline.py")
    st.stop()

df = result.processed_df
db = st.session_state["db"]
run_id = st.session_state.get("current_run_id")

# Filter controls
f1, f2, f3, f4 = st.columns(4)
with f1:
    dec_filter = st.multiselect("Decision", options=["Keep", "Review", "Reject"], default=["Keep", "Review", "Reject"])
with f2:
    cat_filter = st.multiselect(
        "Quality Category",
        options=["Excellent", "Good", "Moderate", "Poor"],
        default=["Excellent", "Good", "Moderate", "Poor"],
    )
with f3:
    all_langs = sorted(df["detected_language"].astype(str).unique().tolist())
    lang_filter = st.multiselect("Detected Language", options=all_langs, default=all_langs)
with f4:
    issue_filter = st.selectbox(
        "Issue Filter",
        options=["All", "Duplicate (Exact or Near)", "Exact Duplicate", "Near-Duplicate", "Toxic", "Language Mismatch", "PII Detected"],
    )

s1, s2, s3, s4 = st.columns([1.4, 1.2, 1, 0.8])
with s1:
    search_q = st.text_input("Search Text or Record ID", placeholder="e.g. SYN-00012 or gradient")
with s2:
    score_range = st.slider("Quality Score Range", 0.0, 100.0, (0.0, 100.0), 1.0)
with s3:
    sort_col = st.selectbox(
        "Sort By",
        options=["quality_score", "word_count", "toxicity_score", "near_dup_similarity", "record_id"],
        format_func=lambda c: {
            "quality_score": "Quality Score",
            "word_count": "Word Count",
            "toxicity_score": "Toxicity Score",
            "near_dup_similarity": "Similarity Score",
            "record_id": "Record ID",
        }[c],
    )
with s4:
    sort_asc = st.checkbox("Ascending", value=False)

filtered = df[
    df["quality_category"].isin(cat_filter)
    & df["final_decision"].isin(dec_filter)
    & df["detected_language"].astype(str).isin(lang_filter)
    & (df["quality_score"] >= score_range[0])
    & (df["quality_score"] <= score_range[1])
].copy()

if issue_filter == "Duplicate (Exact or Near)":
    filtered = filtered[filtered["is_exact_duplicate"] | filtered["is_near_duplicate"]]
elif issue_filter == "Exact Duplicate":
    filtered = filtered[filtered["is_exact_duplicate"]]
elif issue_filter == "Near-Duplicate":
    filtered = filtered[filtered["is_near_duplicate"]]
elif issue_filter == "Toxic":
    filtered = filtered[filtered["is_toxic"] | filtered["needs_toxicity_review"]]
elif issue_filter == "Language Mismatch":
    filtered = filtered[filtered["language_status"] == "mismatch"]
elif issue_filter == "PII Detected":
    filtered = filtered[filtered["pii_detected"]]

if search_q.strip():
    q = search_q.strip().lower()
    mask = (
        filtered["record_id"].astype(str).str.lower().str.contains(q, na=False)
        | filtered["cleaned_text"].astype(str).str.lower().str.contains(q, na=False)
    )
    filtered = filtered[mask]

filtered = filtered.sort_values(by=sort_col, ascending=sort_asc, kind="mergesort")

# Pagination
total_matches = len(filtered)
p1, p2, p3 = st.columns([1.5, 1, 1])
with p2:
    page_size = st.selectbox("Rows per page", options=[25, 50, 100], index=0)
total_pages = max(1, math.ceil(total_matches / page_size))
with p3:
    current_page = int(st.number_input("Page", min_value=1, max_value=total_pages, value=min(st.session_state.get("inspector_page", 1), total_pages)))
    st.session_state["inspector_page"] = current_page
with p1:
    start_idx = (current_page - 1) * page_size
    end_idx = min(start_idx + page_size, total_matches)
    st.caption(f"Showing {start_idx + 1 if total_matches else 0}–{end_idx} of {total_matches:,} matching records (Page {current_page}/{total_pages}).")

page_df = filtered.iloc[start_idx:end_idx]

display_cols = [
    "record_id",
    "quality_score",
    "quality_category",
    "final_decision",
    "detected_language",
    "word_count",
    "toxicity_score",
    "is_exact_duplicate",
    "is_near_duplicate",
    "near_dup_similarity",
    "human_override",
]
st.dataframe(page_df[display_cols], use_container_width=True, hide_index=True)

if total_matches > 0:
    st.divider()
    section_header("Detailed Record Inspection & Human Override", "Inspect component-level scores and override automated decisions.")
    selectable_ids = page_df["record_id"].astype(str).tolist()
    selected_id = st.selectbox("Select Record ID (from current page)", options=selectable_ids)
    rec = df[df["record_id"].astype(str) == selected_id].iloc[0]

    left, right = st.columns([1.6, 1])
    with left:
        st.markdown("**Original Text**")
        st.text_area("Original", value=str(rec["original_text"]), height=110, disabled=True, label_visibility="collapsed")
        st.markdown("**Cleaned Text**")
        st.text_area("Cleaned", value=str(rec["cleaned_text"]), height=110, disabled=True, label_visibility="collapsed")
        st.info(f"**Decision Explanation:** {rec['decision_reason']}")

        st.markdown("**Quality Score Component Breakdown**")
        comp_df = pd.DataFrame(
            [
                {"Component": "Language Suitability", "Points": rec.get("score_language", 0.0)},
                {"Component": "Length Suitability", "Points": rec.get("score_length", 0.0)},
                {"Component": "Content Completeness", "Points": rec.get("score_completeness", 0.0)},
                {"Component": "Readability", "Points": rec.get("score_readability", 0.0)},
                {"Component": "Toxicity Safety", "Points": rec.get("score_toxicity_safety", 0.0)},
                {"Component": "Uniqueness", "Points": rec.get("score_uniqueness", 0.0)},
                {"Component": "Domain Relevance", "Points": rec.get("score_domain", 0.0)},
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with right:
        dec_tone = {"Keep": "success", "Review": "warning", "Reject": "danger"}.get(str(rec["final_decision"]), "neutral")
        dup_group = rec.get("exact_dup_group_id") or rec.get("near_dup_group_id") or "None"
        render_html(
            f'<div class="a21-card">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
            f'<strong>{safe_text(selected_id)}</strong>{status_badge(str(rec["final_decision"]), tone=dec_tone)}'
            f'</div>'
            f'<div style="font-size:0.85rem;line-height:1.65;">'
            f'<div><strong>Quality Score:</strong> {rec["quality_score"]:.2f} / 100 ({safe_text(rec["quality_category"])})</div>'
            f'<div><strong>Automated Decision:</strong> {safe_text(rec["automated_decision"])}</div>'
            f'<div><strong>Human Override:</strong> {safe_text(rec["human_override"])}</div>'
            f'<div><strong>Language:</strong> {safe_text(rec["detected_language"])} (conf {rec["language_confidence"]:.2f}, {safe_text(rec["language_status"])})</div>'
            f'<div><strong>Length:</strong> {int(rec["word_count"])} words · {int(rec["char_count"])} chars</div>'
            f'<div><strong>Toxicity:</strong> {rec["toxicity_score"]:.3f} ({safe_text(rec["toxicity_prediction_source"])})</div>'
            f'<div><strong>Duplicate Group:</strong> {safe_text(dup_group)}</div>'
            f'<div><strong>Near-Dup Similarity:</strong> {rec["near_dup_similarity"]:.3f}</div>'
            f'<div><strong>PII:</strong> {safe_text(rec["pii_types"] or "None")}</div>'
            f'</div>'
            f'</div>'
        )

        with st.form(key=f"override_{selected_id}"):
            new_dec = st.selectbox(
                "Human Override Decision",
                options=["Keep", "Review", "Reject"],
                index=["Keep", "Review", "Reject"].index(str(rec["final_decision"])),
            )
            note = st.text_input("Reviewer Note", placeholder="Reason for manual override...")
            if st.form_submit_button("Save Human Override", type="primary", use_container_width=True):
                idx_mask = df["record_id"].astype(str) == selected_id
                df.loc[idx_mask, "final_decision"] = new_dec
                df.loc[idx_mask, "human_override"] = True
                result.curated_df = df[df["final_decision"] == "Keep"].copy().reset_index(drop=True)
                result.report_card = build_report_card(
                    df,
                    result.report_card.get("stage_stats", {}),
                    result.duration_seconds,
                )
                if run_id:
                    db.save_human_override(
                        run_id=run_id,
                        record_id=selected_id,
                        automated_decision=str(rec["automated_decision"]),
                        override_decision=new_dec,
                        reviewer_note=note,
                    )
                st.success(f"Saved human override for `{selected_id}` -> `{new_dec}`.")
                st.rerun()
