"""Reusable UI design-system components for A21 DataGuard."""

from __future__ import annotations

from typing import Optional

import streamlit as st

from ui.theme import LOGO_SVG, render_html, safe_text


def status_badge(label: str, tone: str = "info") -> str:
    """Return an HTML pill badge with semantic tone (info, success, warning, danger, neutral)."""
    tone_class = {
        "info": "a21-badge",
        "success": "a21-badge a21-badge-success",
        "warning": "a21-badge a21-badge-warning",
        "danger": "a21-badge a21-badge-danger",
        "neutral": "a21-badge a21-badge-neutral",
    }.get(tone, "a21-badge")
    return f'<span class="{tone_class}">{safe_text(label)}</span>'


def page_header(
    title: str,
    description: str,
    badge: str = "",
    badge_tone: str = "info",
    show_logo: bool = False,
) -> None:
    """Render a consistent enterprise page header with optional badge."""
    logo_html = LOGO_SVG if show_logo else ""
    badge_html = status_badge(badge, tone=badge_tone) if badge else ""
    render_html(
        f'<div class="a21-page-header">'
        f'<div style="display:flex;align-items:center;gap:12px;">'
        f'{logo_html}'
        f'<div>'
        f'<div class="a21-page-title-row">'
        f'<h1 class="a21-page-title">{safe_text(title)}</h1>'
        f'{badge_html}'
        f'</div>'
        f'<p class="a21-page-desc">{safe_text(description)}</p>'
        f'</div>'
        f'</div>'
        f'</div>'
    )


def section_header(title: str, subtitle: str = "") -> None:
    """Render a clean section header with optional muted subtitle."""
    sub_html = f'<p class="a21-section-sub">{safe_text(subtitle)}</p>' if subtitle else ""
    render_html(
        f'<div class="a21-section-hdr">'
        f'<h3 class="a21-section-title">{safe_text(title)}</h3>'
        f'{sub_html}'
        f'</div>'
    )


def metric_card(
    label: str,
    value: str,
    explanation: str = "",
    icon: str = "",
    delta_text: Optional[str] = None,
    delta_positive: Optional[bool] = None,
) -> None:
    """Render a polished SaaS KPI metric card."""
    delta_html = ""
    if delta_text:
        cls = "a21-delta-pos" if delta_positive else ("a21-delta-neg" if delta_positive is False else "")
        delta_html = f'<span class="{cls}">{safe_text(delta_text)}</span>'

    sub_parts = [p for p in [delta_html, safe_text(explanation) if explanation else ""] if p]
    sub_html = f'<div class="a21-metric-sub">{" · ".join(sub_parts)}</div>' if sub_parts else ""
    icon_html = f'<span class="a21-metric-icon">{safe_text(icon)}</span>' if icon else ""

    render_html(
        f'<div class="a21-metric-card">'
        f'<div class="a21-metric-top">'
        f'<span class="a21-metric-label">{safe_text(label)}</span>'
        f'{icon_html}'
        f'</div>'
        f'<div class="a21-metric-value">{safe_text(value)}</div>'
        f'{sub_html}'
        f'</div>'
    )


def empty_state(
    title: str,
    description: str,
    icon: str = "🛡️",
) -> None:
    """Render a clean empty-state card."""
    render_html(
        f'<div class="a21-empty-state">'
        f'<div class="a21-empty-icon">{safe_text(icon)}</div>'
        f'<div class="a21-empty-title">{safe_text(title)}</div>'
        f'<div class="a21-empty-desc">{safe_text(description)}</div>'
        f'</div>'
    )


def pipeline_step_row(step_num: int, name: str, status: str = "Pending", detail: str = "") -> None:
    """Render a single pipeline stage row with status badge."""
    tone_map = {
        "Completed": "success",
        "Running": "info",
        "Disabled": "neutral",
        "Fallback": "warning",
        "Pending": "neutral",
    }
    badge_html = status_badge(status, tone=tone_map.get(status, "neutral"))
    detail_html = f'<span style="font-size:0.8rem;color:var(--a21-muted);margin-left:8px;">{safe_text(detail)}</span>' if detail else ""
    render_html(
        f'<div class="a21-step-row">'
        f'<div class="a21-step-left">'
        f'<span class="a21-step-num">{step_num}</span>'
        f'<span>{safe_text(name)}</span>'
        f'{detail_html}'
        f'</div>'
        f'<div>{badge_html}</div>'
        f'</div>'
    )
