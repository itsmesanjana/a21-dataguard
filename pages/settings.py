"""Application & Pipeline Settings page."""

from __future__ import annotations

import streamlit as st

from config.settings import DOMAIN_DESCRIPTIONS, SUPPORTED_LANGUAGES, PipelineConfig, get_settings
from ui.components import page_header, section_header

settings = get_settings()
db = st.session_state["db"]
cfg: PipelineConfig = st.session_state["pipeline_config"]

page_header(
    "Settings",
    "Configure default pipeline thresholds, quality weights, PII redaction, appearance, and runtime diagnostics.",
    badge="Configuration",
    badge_tone="info",
)

col_left, col_right = st.columns([1.4, 1])

with col_left:
    section_header("Default Pipeline Configuration", "Changes apply to future pipeline runs and can be persisted to SQLite.")

    s1, s2 = st.columns(2)
    with s1:
        lang_codes = list(SUPPORTED_LANGUAGES.keys())
        target_lang = st.selectbox(
            "Expected Language",
            options=lang_codes,
            index=lang_codes.index(cfg.target_language) if cfg.target_language in lang_codes else 0,
            format_func=lambda k: f"{SUPPORTED_LANGUAGES[k]} ({k})",
        )
        allow_multi = st.checkbox("Allow Multiple Languages", value=cfg.allow_multiple_languages)
        min_words = st.number_input("Minimum Words", min_value=1, max_value=500, value=int(cfg.min_words))
        max_words = st.number_input("Maximum Words", min_value=10, max_value=10000, value=int(cfg.max_words))
        min_chars = st.number_input("Minimum Characters", min_value=1, max_value=1000, value=int(cfg.min_chars))
        max_chars = st.number_input("Maximum Characters", min_value=50, max_value=50000, value=int(cfg.max_chars))

    with s2:
        near_thresh = st.slider("Duplicate Similarity Threshold", 0.65, 0.99, float(cfg.near_dup_threshold), 0.01)
        tox_thresh = st.slider("Toxicity Reject Threshold", 0.10, 0.95, float(cfg.toxicity_threshold), 0.05)
        keep_thresh = st.slider("Keep Score Threshold", 40.0, 95.0, float(cfg.keep_score_threshold), 1.0)
        review_thresh = st.slider("Review Score Threshold", 10.0, 80.0, float(cfg.review_score_threshold), 1.0)
        enable_pii = st.checkbox("Enable PII Detection", value=cfg.enable_pii_detection)
        redact_pii = st.checkbox("Redact Detected PII ([EMAIL], [PHONE], ...)", value=cfg.redact_pii, disabled=not enable_pii)

    st.markdown("**Quality Scoring Weights** *(normalized to 100% automatically)*")
    w_cols = st.columns(6)
    w_lang = w_cols[0].number_input("Language", 0.0, 100.0, float(cfg.weights.language_suitability), 1.0, key="set_w_lang")
    w_len = w_cols[1].number_input("Length", 0.0, 100.0, float(cfg.weights.length_suitability), 1.0, key="set_w_len")
    w_comp = w_cols[2].number_input("Complete", 0.0, 100.0, float(cfg.weights.content_completeness), 1.0, key="set_w_comp")
    w_read = w_cols[3].number_input("Readability", 0.0, 100.0, float(cfg.weights.readability), 1.0, key="set_w_read")
    w_tox = w_cols[4].number_input("Toxicity", 0.0, 100.0, float(cfg.weights.toxicity_safety), 1.0, key="set_w_tox")
    w_uniq = w_cols[5].number_input("Uniqueness", 0.0, 100.0, float(cfg.weights.uniqueness), 1.0, key="set_w_uniq")

    validation_errors = []
    if min_words >= max_words:
        validation_errors.append("Minimum Words must be less than Maximum Words.")
    if min_chars >= max_chars:
        validation_errors.append("Minimum Characters must be less than Maximum Characters.")
    if review_thresh >= keep_thresh:
        validation_errors.append("Review Score Threshold must be lower than Keep Score Threshold.")

    for err in validation_errors:
        st.error(err)

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Save Configuration as Default", type="primary", disabled=bool(validation_errors), use_container_width=True):
            cfg.target_language = target_lang
            cfg.allow_multiple_languages = allow_multi
            cfg.min_words = int(min_words)
            cfg.max_words = int(max_words)
            cfg.min_chars = int(min_chars)
            cfg.max_chars = int(max_chars)
            cfg.near_dup_threshold = float(near_thresh)
            cfg.toxicity_threshold = float(tox_thresh)
            cfg.keep_score_threshold = float(keep_thresh)
            cfg.review_score_threshold = float(review_thresh)
            cfg.enable_pii_detection = enable_pii
            cfg.redact_pii = redact_pii
            cfg.weights.language_suitability = float(w_lang)
            cfg.weights.length_suitability = float(w_len)
            cfg.weights.content_completeness = float(w_comp)
            cfg.weights.readability = float(w_read)
            cfg.weights.toxicity_safety = float(w_tox)
            cfg.weights.uniqueness = float(w_uniq)
            st.session_state["pipeline_config"] = cfg
            db.save_config_preset("default", cfg.to_dict())
            st.success("Default pipeline configuration validated and saved to SQLite.")

    with b2:
        if st.button("Reset to Factory Defaults", use_container_width=True):
            st.session_state["confirm_reset_cfg"] = True

    if st.session_state.get("confirm_reset_cfg"):
        st.warning("Confirm resetting all pipeline thresholds and weights to factory defaults?")
        c_yes, c_no = st.columns(2)
        if c_yes.button("Confirm Reset", type="primary", use_container_width=True):
            st.session_state["pipeline_config"] = PipelineConfig()
            db.save_config_preset("default", st.session_state["pipeline_config"].to_dict())
            st.session_state["confirm_reset_cfg"] = False
            st.success("Pipeline configuration reset to factory defaults.")
            st.rerun()
        if c_no.button("Cancel", use_container_width=True):
            st.session_state["confirm_reset_cfg"] = False
            st.rerun()

with col_right:
    section_header("Appearance & Runtime", "UI theme and ML inference mode.")
    theme_choice = st.radio(
        "UI Theme",
        options=["light", "dark"],
        index=0 if st.session_state.get("theme_mode", "light") == "light" else 1,
        horizontal=True,
    )
    if theme_choice != st.session_state.get("theme_mode"):
        st.session_state["theme_mode"] = theme_choice
        st.rerun()

    offline = st.checkbox(
        "Offline / Fallback ML Mode (TF-IDF + Heuristic Toxicity)",
        value=bool(st.session_state.get("offline_mode", False)),
    )
    st.session_state["offline_mode"] = offline

    section_header("Environment & Storage Diagnostics")
    st.markdown(
        f"- **Product:** `{settings.app_name}`\n"
        f"- **Database Path:** `{settings.db_path}`\n"
        f"- **Exports Directory:** `{settings.exports_dir}`\n"
        f"- **Embedding Model:** `{settings.embedding_model_name}`\n"
        f"- **Toxicity Model:** `detoxify ({settings.toxicity_model_name})`\n"
        f"- **Max Upload Size:** `{settings.max_upload_mb} MB`\n"
        f"- **Supported Domains:** `{', '.join(DOMAIN_DESCRIPTIONS.keys())}`"
    )
