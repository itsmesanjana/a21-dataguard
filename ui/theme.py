"""Centralized theme, CSS design tokens, safe HTML rendering, and session state."""

from __future__ import annotations

import html
import re

import streamlit as st

from config.settings import PipelineConfig, get_settings
from database.db import DatabaseManager

APP_VERSION = "v1.0.0"

# Single-line flush-left SVG so CommonMark never treats lines as indented code blocks
LOGO_SVG = (
    '<svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="36" height="36" rx="10" fill="#1E3A8A"/>'
    '<path d="M18 6.5L27.5 10.75V17.5C27.5 23.3 23.4 28.4 18 29.9C12.6 28.4 8.5 23.3 8.5 17.5V10.75L18 6.5Z" '
    'stroke="#60A5FA" stroke-width="1.8" fill="#2563EB" fill-opacity="0.3"/>'
    '<path d="M13.5 18.2L16.5 21.2L22.6 14.9" stroke="#FFFFFF" stroke-width="2.3" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    '</svg>'
)


def render_html(markup: str) -> None:
    """Strip leading indentation from every line before rendering via st.markdown.

    Prevents CommonMark from interpreting 4+ space indented HTML lines as <pre><code> blocks.
    """
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def safe_text(value: object) -> str:
    """HTML-escape untrusted text before embedding in any UI template."""
    return html.escape(str(value if value is not None else ""), quote=True)


def init_session_state() -> None:
    """Initialize shared Streamlit session state safely without clobbering active data."""
    settings = get_settings()
    if "db" not in st.session_state:
        st.session_state["db"] = DatabaseManager(settings.db_path)
    if "pipeline_config" not in st.session_state:
        saved = st.session_state["db"].load_config_preset("default")
        st.session_state["pipeline_config"] = PipelineConfig.from_dict(saved) if saved else PipelineConfig()
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "light"
    if "offline_mode" not in st.session_state:
        st.session_state["offline_mode"] = settings.offline_mode
    if "raw_df" not in st.session_state:
        st.session_state["raw_df"] = None
    if "dataset_meta" not in st.session_state:
        st.session_state["dataset_meta"] = None
    if "current_dataset_id" not in st.session_state:
        st.session_state["current_dataset_id"] = None
    if "curation_result" not in st.session_state:
        st.session_state["curation_result"] = None
    if "current_run_id" not in st.session_state:
        st.session_state["current_run_id"] = None
    if "benchmark_comparison" not in st.session_state:
        st.session_state["benchmark_comparison"] = None
    if "inspector_page" not in st.session_state:
        st.session_state["inspector_page"] = 1


def apply_custom_theme() -> None:
    """Inject centralized SaaS CSS variables and component styles."""
    mode = st.session_state.get("theme_mode", "light")
    if mode == "dark":
        bg = "#0B1120"
        sidebar_bg = "#0F172A"
        card_bg = "#111827"
        subtle_bg = "#1E293B"
        border = "#1F2937"
        text = "#F8FAFC"
        muted = "#94A3B8"
        accent = "#3B82F6"
        accent_soft = "rgba(59, 130, 246, 0.14)"
        shadow = "0 1px 3px rgba(0, 0, 0, 0.35)"
    else:
        bg = "#F8FAFC"
        sidebar_bg = "#FFFFFF"
        card_bg = "#FFFFFF"
        subtle_bg = "#F1F5F9"
        border = "#E2E8F0"
        text = "#0F172A"
        muted = "#475569"
        accent = "#2563EB"
        accent_soft = "rgba(37, 99, 235, 0.08)"
        shadow = "0 1px 3px rgba(15, 23, 42, 0.05), 0 1px 2px rgba(15, 23, 42, 0.03)"

    css = f"""
<style>
:root {{
--a21-bg: {bg};
--a21-sidebar-bg: {sidebar_bg};
--a21-card-bg: {card_bg};
--a21-subtle-bg: {subtle_bg};
--a21-border: {border};
--a21-text: {text};
--a21-muted: {muted};
--a21-accent: {accent};
--a21-accent-soft: {accent_soft};
--a21-shadow: {shadow};
}}
.stApp {{
background-color: var(--a21-bg);
color: var(--a21-text);
font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}}
section[data-testid="stSidebar"] {{
background-color: var(--a21-sidebar-bg);
border-right: 1px solid var(--a21-border);
}}
.block-container {{
padding-top: 1.5rem;
padding-bottom: 2.5rem;
max-width: 1320px;
}}
.a21-page-header {{
display: flex;
flex-wrap: wrap;
align-items: center;
justify-content: space-between;
gap: 1rem;
padding-bottom: 1rem;
margin-bottom: 1.25rem;
border-bottom: 1px solid var(--a21-border);
}}
.a21-page-title-row {{
display: flex;
align-items: center;
gap: 0.65rem;
flex-wrap: wrap;
}}
.a21-page-title {{
font-size: 1.55rem;
font-weight: 700;
letter-spacing: -0.025em;
color: var(--a21-text);
margin: 0;
line-height: 1.25;
}}
.a21-page-desc {{
font-size: 0.92rem;
color: var(--a21-muted);
margin: 0.3rem 0 0 0;
line-height: 1.45;
}}
.a21-badge {{
display: inline-flex;
align-items: center;
gap: 0.3rem;
padding: 0.2rem 0.65rem;
border-radius: 999px;
font-size: 0.75rem;
font-weight: 600;
line-height: 1.2;
background-color: var(--a21-accent-soft);
color: var(--a21-accent);
border: 1px solid rgba(37, 99, 235, 0.18);
}}
.a21-badge-success {{
background-color: rgba(22, 163, 74, 0.10);
color: #15803D;
border-color: rgba(22, 163, 74, 0.22);
}}
.a21-badge-warning {{
background-color: rgba(217, 119, 6, 0.10);
color: #B45309;
border-color: rgba(217, 119, 6, 0.22);
}}
.a21-badge-danger {{
background-color: rgba(220, 38, 38, 0.10);
color: #B91C1C;
border-color: rgba(220, 38, 38, 0.22);
}}
.a21-badge-neutral {{
background-color: var(--a21-subtle-bg);
color: var(--a21-muted);
border-color: var(--a21-border);
}}
.a21-metric-card {{
background-color: var(--a21-card-bg);
border: 1px solid var(--a21-border);
border-radius: 12px;
padding: 1rem 1.15rem;
box-shadow: var(--a21-shadow);
transition: transform 0.15s ease, box-shadow 0.15s ease;
height: 100%;
}}
.a21-metric-card:hover {{
transform: translateY(-1px);
box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
}}
.a21-metric-top {{
display: flex;
align-items: center;
justify-content: space-between;
margin-bottom: 0.45rem;
}}
.a21-metric-label {{
font-size: 0.8rem;
font-weight: 600;
color: var(--a21-muted);
text-transform: uppercase;
letter-spacing: 0.03em;
}}
.a21-metric-icon {{
font-size: 1rem;
opacity: 0.85;
}}
.a21-metric-value {{
font-size: 1.65rem;
font-weight: 700;
letter-spacing: -0.02em;
color: var(--a21-text);
line-height: 1.2;
}}
.a21-metric-sub {{
font-size: 0.78rem;
color: var(--a21-muted);
margin-top: 0.35rem;
display: flex;
align-items: center;
gap: 0.4rem;
flex-wrap: wrap;
}}
.a21-delta-pos {{ color: #15803D; font-weight: 600; }}
.a21-delta-neg {{ color: #B91C1C; font-weight: 600; }}
.a21-section-hdr {{
margin: 1.25rem 0 0.75rem 0;
}}
.a21-section-title {{
font-size: 1.08rem;
font-weight: 700;
color: var(--a21-text);
margin: 0;
}}
.a21-section-sub {{
font-size: 0.84rem;
color: var(--a21-muted);
margin: 0.15rem 0 0 0;
}}
.a21-card {{
background-color: var(--a21-card-bg);
border: 1px solid var(--a21-border);
border-radius: 12px;
padding: 1.15rem 1.25rem;
box-shadow: var(--a21-shadow);
margin-bottom: 0.85rem;
}}
.a21-empty-state {{
background-color: var(--a21-card-bg);
border: 1px dashed var(--a21-border);
border-radius: 14px;
padding: 2.25rem 1.5rem;
text-align: center;
margin: 1rem 0 1.5rem 0;
box-shadow: var(--a21-shadow);
}}
.a21-empty-icon {{
font-size: 2.2rem;
margin-bottom: 0.5rem;
}}
.a21-empty-title {{
font-size: 1.2rem;
font-weight: 700;
color: var(--a21-text);
margin: 0 0 0.35rem 0;
}}
.a21-empty-desc {{
font-size: 0.92rem;
color: var(--a21-muted);
max-width: 560px;
margin: 0 auto 0.25rem auto;
line-height: 1.5;
}}
.a21-step-row {{
display: flex;
align-items: center;
justify-content: space-between;
padding: 0.6rem 0.85rem;
border: 1px solid var(--a21-border);
border-radius: 10px;
background-color: var(--a21-card-bg);
margin-bottom: 0.45rem;
}}
.a21-step-left {{
display: flex;
align-items: center;
gap: 0.65rem;
font-size: 0.9rem;
font-weight: 600;
color: var(--a21-text);
}}
.a21-step-num {{
width: 22px;
height: 22px;
border-radius: 999px;
display: inline-flex;
align-items: center;
justify-content: center;
font-size: 0.75rem;
font-weight: 700;
background-color: var(--a21-subtle-bg);
color: var(--a21-muted);
}}
.a21-sidebar-brand {{
display: flex;
align-items: center;
gap: 10px;
padding: 0.25rem 0 0.85rem 0;
border-bottom: 1px solid var(--a21-border);
margin-bottom: 0.5rem;
}}
.a21-sidebar-footer {{
margin-top: 1.5rem;
padding-top: 0.75rem;
border-top: 1px solid var(--a21-border);
font-size: 0.75rem;
color: var(--a21-muted);
}}
@media (max-width: 768px) {{
.block-container {{ padding-top: 1rem; padding-left: 0.85rem; padding-right: 0.85rem; }}
.a21-page-title {{ font-size: 1.3rem; }}
.a21-metric-value {{ font-size: 1.35rem; }}
}}
</style>
"""
    render_html(css)


def render_sidebar_brand() -> None:
    """Render consistent sidebar branding and bottom version metadata."""
    with st.sidebar:
        render_html(
            f'<div class="a21-sidebar-brand">'
            f'{LOGO_SVG}'
            f'<div>'
            f'<div style="font-weight:700;font-size:1.02rem;line-height:1.2;">A21 DataGuard</div>'
            f'<div style="font-size:0.75rem;color:var(--a21-muted);">Training Data Intelligence</div>'
            f'</div>'
            f'</div>'
        )


def render_sidebar_footer() -> None:
    """Render product & version footer at the bottom of the sidebar."""
    with st.sidebar:
        render_html(
            f'<div class="a21-sidebar-footer">'
            f'<div><strong>A21 DataGuard</strong> · {APP_VERSION}</div>'
            f'<div style="margin-top:2px;">Local SQLite · Open-Source ML</div>'
            f'</div>'
        )
