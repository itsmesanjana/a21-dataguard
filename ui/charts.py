"""Interactive Plotly charts for A21 DataGuard."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = {
    "Keep": "#16A34A",
    "Review": "#D97706",
    "Reject": "#DC2626",
    "Excellent": "#15803D",
    "Good": "#2563EB",
    "Moderate": "#D97706",
    "Poor": "#DC2626",
}


def _apply_chart_layout(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12),
        margin=dict(t=46, b=28, l=24, r=16),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def chart_decision_breakdown(df: pd.DataFrame) -> go.Figure:
    counts = df["final_decision"].value_counts().reset_index()
    counts.columns = ["Decision", "Count"]
    fig = px.pie(
        counts,
        names="Decision",
        values="Count",
        hole=0.55,
        color="Decision",
        color_discrete_map=PALETTE,
        title="Record Decision Breakdown",
    )
    return _apply_chart_layout(fig)


def chart_quality_category_distribution(df: pd.DataFrame) -> go.Figure:
    order = ["Excellent", "Good", "Moderate", "Poor"]
    counts = df["quality_category"].value_counts().reindex(order, fill_value=0).reset_index()
    counts.columns = ["Category", "Count"]
    fig = px.bar(
        counts,
        x="Category",
        y="Count",
        color="Category",
        color_discrete_map=PALETTE,
        text="Count",
        title="Dataset Quality Distribution",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    return _apply_chart_layout(fig)


def chart_quality_histogram(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df,
        x="quality_score",
        color="final_decision",
        nbins=25,
        color_discrete_map=PALETTE,
        title="Quality Score Distribution (0–100)",
        labels={"quality_score": "Quality Score", "final_decision": "Decision"},
    )
    fig.update_layout(barmode="overlay")
    fig.update_traces(opacity=0.82)
    return _apply_chart_layout(fig)


def chart_language_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["detected_language"].value_counts().head(8).reset_index()
    counts.columns = ["Language", "Count"]
    fig = px.bar(
        counts,
        x="Language",
        y="Count",
        text="Count",
        color_discrete_sequence=["#4F46E5"],
        title="Top Detected Languages",
    )
    fig.update_traces(textposition="outside")
    return _apply_chart_layout(fig)


def chart_duplicate_summary(report_card: Dict[str, Any]) -> go.Figure:
    total = int(report_card.get("original_record_count", 0))
    exact = int(report_card.get("exact_duplicates_detected", 0))
    near = int(report_card.get("near_duplicates_detected", 0))
    unique_kept = max(0, total - exact - near)

    fig = go.Figure(
        data=[
            go.Bar(
                x=["Unique / Representative", "Exact Duplicates", "Near-Duplicates"],
                y=[unique_kept, exact, near],
                marker_color=["#2563EB", "#DC2626", "#D97706"],
                text=[unique_kept, exact, near],
                textposition="auto",
            )
        ]
    )
    fig.update_layout(title="Duplicate Detection Summary", yaxis_title="Records")
    return _apply_chart_layout(fig)


def chart_reason_breakdown(report_card: Dict[str, Any]) -> go.Figure:
    breakdown = report_card.get("reason_breakdown", {})
    items = sorted(breakdown.items(), key=lambda x: x[1], reverse=True)
    labels = [k for k, _ in items]
    values = [v for _, v in items]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color="#2563EB",
            text=values,
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Detected Issues & Flagging Breakdown",
        xaxis_title="Record Count",
        yaxis=dict(autorange="reversed"),
    )
    fig = _apply_chart_layout(fig, height=360)
    fig.update_layout(margin=dict(l=145))
    return fig


def chart_before_after_comparison(report_card: Dict[str, Any]) -> go.Figure:
    raw_count = report_card.get("original_record_count", 0)
    cur_count = report_card.get("curated_record_count", 0)
    raw_avg = report_card.get("raw_avg_quality_score", 0)
    cur_avg = report_card.get("curated_avg_quality_score", 0)

    fig = go.Figure(
        data=[
            go.Bar(name="Raw Dataset", x=["Record Count", "Avg Quality Score"], y=[raw_count, raw_avg], marker_color="#64748B"),
            go.Bar(name="Curated Dataset", x=["Record Count", "Avg Quality Score"], y=[cur_count, cur_avg], marker_color="#2563EB"),
        ]
    )
    fig.update_layout(barmode="group", title="Raw vs. Curated Dataset Summary")
    return _apply_chart_layout(fig)


def chart_benchmark_comparison(comparison: Dict[str, Any]) -> go.Figure:
    rows = comparison.get("summary_table", [])
    labels = [r["metric_label"] for r in rows]
    raw_vals = [r["raw_value"] for r in rows]
    cur_vals = [r["curated_value"] for r in rows]

    fig = go.Figure(
        data=[
            go.Bar(name="Raw Dataset", x=labels, y=raw_vals, marker_color="#64748B", text=[f"{v:.3f}" for v in raw_vals], textposition="auto"),
            go.Bar(name="Curated Dataset", x=labels, y=cur_vals, marker_color="#16A34A", text=[f"{v:.3f}" for v in cur_vals], textposition="auto"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title=f"Downstream Retrieval Benchmark (Top-{comparison.get('top_k', 5)})",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1.08]),
    )
    return _apply_chart_layout(fig, height=360)
