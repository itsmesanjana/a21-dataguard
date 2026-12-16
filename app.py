"""A21 DataGuard - Main Streamlit application entry point."""

from __future__ import annotations

import streamlit as st

from ui.theme import (
    apply_custom_theme,
    init_session_state,
    render_sidebar_brand,
    render_sidebar_footer,
)

st.set_page_config(
    page_title="A21 DataGuard | Training Data Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()
apply_custom_theme()
render_sidebar_brand()

pages = [
    st.Page("pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/upload_dataset.py", title="Upload Dataset", icon=":material/upload_file:"),
    st.Page("pages/curation_pipeline.py", title="Curation Pipeline", icon=":material/tune:"),
    st.Page("pages/record_inspector.py", title="Record Inspector", icon=":material/manage_search:"),
    st.Page("pages/quality_report.py", title="Quality Report", icon=":material/assessment:"),
    st.Page("pages/benchmark_lab.py", title="Benchmark Lab", icon=":material/science:"),
    st.Page("pages/dataset_versions.py", title="Dataset Versions", icon=":material/history:"),
    st.Page("pages/settings.py", title="Settings", icon=":material/settings:"),
]

pg = st.navigation(pages)
pg.run()

render_sidebar_footer()
