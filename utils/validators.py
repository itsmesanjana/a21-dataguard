"""Input validation and safe file-handling utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


class ValidationError(ValueError):
    """Raised when uploaded data or user input fails validation."""


SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def sanitize_filename(filename: str) -> str:
    """Return a safe single-segment filename without path traversal characters."""
    base = Path(filename).name.strip()
    if not base:
        return "dataset"
    cleaned = SAFE_FILENAME_RE.sub("_", base)
    return cleaned.lstrip(".") or "dataset"


def validate_file_extension(filename: str, allowed_extensions: Iterable[str] = (".csv", ".json", ".txt")) -> str:
    """Validate that a filename has an allowed extension and return the lowercase suffix."""
    if not filename or not isinstance(filename, str):
        raise ValidationError("Filename is missing or invalid.")
    suffix = Path(filename).suffix.lower()
    allowed = {ext.lower() for ext in allowed_extensions}
    if suffix not in allowed:
        raise ValidationError(
            f"Unsupported file type '{suffix or 'none'}'. Allowed types: {', '.join(sorted(allowed))}."
        )
    return suffix


def validate_file_size(size_bytes: int, max_mb: int = 50) -> None:
    """Validate file size is non-zero and within the configured limit."""
    if size_bytes <= 0:
        raise ValidationError("The uploaded file is empty (0 bytes).")
    max_bytes = max_mb * 1024 * 1024
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise ValidationError(
            f"File size ({size_mb:.2f} MB) exceeds the {max_mb} MB limit."
        )


def validate_dataframe_not_empty(df: Optional[pd.DataFrame]) -> None:
    """Ensure a DataFrame is non-null and has at least one row and one column."""
    if df is None or df.empty or len(df.columns) == 0:
        raise ValidationError("The dataset contains no records or columns.")


def validate_text_column(df: pd.DataFrame, column_name: str) -> None:
    """Verify the selected text column exists in the DataFrame."""
    validate_dataframe_not_empty(df)
    if not column_name or column_name not in df.columns:
        raise ValidationError(
            f"Selected text column '{column_name}' was not found in dataset columns: {list(df.columns)}."
        )


def ensure_safe_export_path(base_dir: Path, filename: str) -> Path:
    """Resolve an export path strictly inside base_dir, preventing traversal."""
    base_resolved = base_dir.resolve()
    base_resolved.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    candidate = (base_resolved / safe_name).resolve()
    if base_resolved not in candidate.parents and candidate != base_resolved:
        raise ValidationError("Unsafe export path detected.")
    return candidate
