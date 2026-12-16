"""Dataset and report export utilities (CSV, JSON, and PDF)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from utils.validators import ensure_safe_export_path, sanitize_filename


def export_dataset_csv(df: pd.DataFrame, export_dir: Path, filename: str) -> Path:
    """Export a DataFrame to UTF-8 CSV inside export_dir."""
    path = ensure_safe_export_path(export_dir, filename)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def export_dataset_json(df: pd.DataFrame, export_dir: Path, filename: str) -> Path:
    """Export a DataFrame to JSON records inside export_dir."""
    path = ensure_safe_export_path(export_dir, filename)
    records = df.to_dict(orient="records")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False, default=str)
    return path


def export_report_json(
    report_card: Dict[str, Any],
    config_dict: Dict[str, Any],
    export_dir: Path,
    filename: str,
) -> Path:
    """Export the quality report card and configuration as JSON."""
    path = ensure_safe_export_path(export_dir, filename)
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "report_card": report_card,
        "configuration": config_dict,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    return path


def export_report_csv(report_card: Dict[str, Any], export_dir: Path, filename: str) -> Path:
    """Export key report card metrics and breakdown counts as a flat CSV."""
    path = ensure_safe_export_path(export_dir, filename)
    rows = []
    scalar_keys = [
        "original_record_count",
        "curated_record_count",
        "review_record_count",
        "rejected_record_count",
        "retention_percentage",
        "removal_percentage",
        "raw_avg_quality_score",
        "curated_avg_quality_score",
        "exact_duplicates_detected",
        "near_duplicates_detected",
        "empty_records",
        "language_mismatches",
        "toxic_records_flagged",
        "pii_records_detected",
        "duration_seconds",
    ]
    for k in scalar_keys:
        rows.append({"section": "summary", "metric": k, "value": report_card.get(k, "")})
    for k, v in (report_card.get("reason_breakdown") or {}).items():
        rows.append({"section": "reason_breakdown", "metric": k, "value": v})
    for k, v in (report_card.get("category_distribution") or {}).items():
        rows.append({"section": "quality_category", "metric": k, "value": v})

    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


def export_report_pdf(
    report_card: Dict[str, Any],
    dataset_name: str,
    export_dir: Path,
    filename: str,
) -> Path:
    """Generate a clean, structured PDF Quality Report Card using ReportLab."""
    path = ensure_safe_export_path(export_dir, filename)
    doc = SimpleDocTemplate(str(path), pagesize=letter, title="A21 DataGuard Quality Report")
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("A21 DataGuard - Dataset Quality Report Card", styles["Title"]))
    elements.append(
        Paragraph(
            f"Dataset: {sanitize_filename(dataset_name)} | Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            styles["Normal"],
        )
    )
    elements.append(Spacer(1, 14))

    summary_rows = [
        ["Metric", "Value"],
        ["Original Records", str(report_card.get("original_record_count", 0))],
        ["Curated Records (Keep)", str(report_card.get("curated_record_count", 0))],
        ["Flagged for Review", str(report_card.get("review_record_count", 0))],
        ["Rejected Records", str(report_card.get("rejected_record_count", 0))],
        ["Retention Rate", f"{report_card.get('retention_percentage', 0.0):.2f}%"],
        ["Raw Avg Quality Score", f"{report_card.get('raw_avg_quality_score', 0.0):.2f} / 100"],
        ["Curated Avg Quality Score", f"{report_card.get('curated_avg_quality_score', 0.0):.2f} / 100"],
        ["Pipeline Runtime", f"{report_card.get('duration_seconds', 0.0):.2f} s"],
    ]

    t1 = Table(summary_rows, colWidths=[240, 200])
    t1.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(Paragraph("Executive Summary", styles["Heading2"]))
    elements.append(t1)
    elements.append(Spacer(1, 16))

    reason_rows = [["Flag / Removal Reason", "Record Count"]]
    for k, v in (report_card.get("reason_breakdown") or {}).items():
        reason_rows.append([str(k), str(v)])

    t2 = Table(reason_rows, colWidths=[240, 200])
    t2.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(Paragraph("Issue & Removal Breakdown", styles["Heading2"]))
    elements.append(t2)

    doc.build(elements)
    return path


def create_versioned_export_bundle(
    dataset_name: str,
    curated_df: pd.DataFrame,
    report_card: Dict[str, Any],
    config_dict: Dict[str, Any],
    export_dir: Path,
) -> Dict[str, Path]:
    """Export a timestamped, versioned bundle (CSV, JSON, Report JSON, Report PDF)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    stem = sanitize_filename(Path(dataset_name).stem)

    csv_path = export_dataset_csv(curated_df, export_dir, f"{stem}_curated_{stamp}.csv")
    json_path = export_dataset_json(curated_df, export_dir, f"{stem}_curated_{stamp}.json")
    rep_json_path = export_report_json(report_card, config_dict, export_dir, f"{stem}_report_{stamp}.json")
    rep_pdf_path = export_report_pdf(report_card, dataset_name, export_dir, f"{stem}_report_{stamp}.pdf")

    return {
        "curated_csv": csv_path,
        "curated_json": json_path,
        "report_json": rep_json_path,
        "report_pdf": rep_pdf_path,
    }
