"""Data ingestion module for CSV, JSON, and TXT datasets."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import pandas as pd

from utils.logging_config import get_logger
from utils.validators import (
    ValidationError,
    validate_dataframe_not_empty,
    validate_file_extension,
    validate_file_size,
    validate_text_column,
)

logger = get_logger(__name__)

PREFERRED_TEXT_COLUMNS = (
    "text",
    "content",
    "body",
    "document",
    "passage",
    "prompt",
    "response",
    "message",
    "description",
    "sentence",
)


def _read_bytes(source: Union[Path, str, BinaryIO, bytes], filename: Optional[str] = None) -> Tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise ValidationError(f"File not found: {path.name}")
        raw = path.read_bytes()
        return raw, filename or path.name
    if isinstance(source, bytes):
        if not filename:
            raise ValidationError("Filename must be provided when loading raw bytes.")
        return source, filename
    # File-like object (e.g. Streamlit UploadedFile or BytesIO)
    pos = source.tell() if hasattr(source, "tell") else None
    raw = source.read()
    if pos is not None and hasattr(source, "seek"):
        source.seek(pos)
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    inferred_name = filename or getattr(source, "name", "uploaded_dataset.csv")
    return raw, inferred_name


def _parse_csv(raw_bytes: bytes) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, keep_default_na=True)
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValidationError("CSV file contains no data or headers.") from exc
        except pd.errors.ParserError as exc:
            raise ValidationError(f"Malformed CSV file: {exc}") from exc
    raise ValidationError("Unable to decode CSV file with UTF-8 or Latin-1 encoding.")


def _parse_json(raw_bytes: bytes) -> pd.DataFrame:
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")

    stripped = text.strip()
    if not stripped:
        raise ValidationError("JSON file is empty.")

    # Try standard JSON first, then JSON Lines
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            if not parsed:
                raise ValidationError("JSON array is empty.")
            if all(isinstance(item, dict) for item in parsed):
                return pd.DataFrame(parsed)
            return pd.DataFrame({"text": [str(item) if item is not None else "" for item in parsed]})
        if isinstance(parsed, dict):
            for key in ("records", "data", "items", "rows", "documents"):
                if key in parsed and isinstance(parsed[key], list):
                    return pd.DataFrame(parsed[key])
            # Single record dict or column-oriented dict
            if all(isinstance(v, list) for v in parsed.values()):
                return pd.DataFrame(parsed)
            return pd.DataFrame([parsed])
        raise ValidationError("Unsupported JSON root structure. Expected array of objects or records.")
    except json.JSONDecodeError:
        # Attempt JSONL (one JSON object per line)
        rows: List[Dict[str, Any]] = []
        for idx, line in enumerate(stripped.splitlines(), start=1):
            line_s = line.strip()
            if not line_s:
                continue
            try:
                obj = json.loads(line_s)
                if isinstance(obj, dict):
                    rows.append(obj)
                else:
                    rows.append({"text": str(obj)})
            except json.JSONDecodeError as exc:
                raise ValidationError(f"Malformed JSON at line {idx}: {exc}") from exc
        if not rows:
            raise ValidationError("JSONL file contains no valid records.")
        return pd.DataFrame(rows)


def _parse_txt(raw_bytes: bytes) -> pd.DataFrame:
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")
    lines = text.splitlines()
    if not lines:
        raise ValidationError("TXT file contains no lines.")
    return pd.DataFrame({"text": lines})


def load_raw_dataset(
    source: Union[Path, str, BinaryIO, bytes],
    filename: Optional[str] = None,
    max_mb: int = 50,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load and validate a CSV, JSON, or TXT dataset into a DataFrame."""
    raw_bytes, resolved_name = _read_bytes(source, filename=filename)
    ext = validate_file_extension(resolved_name)
    validate_file_size(len(raw_bytes), max_mb=max_mb)

    if ext == ".csv":
        df = _parse_csv(raw_bytes)
    elif ext == ".json":
        df = _parse_json(raw_bytes)
    elif ext == ".txt":
        df = _parse_txt(raw_bytes)
    else:
        raise ValidationError(f"Unsupported extension: {ext}")

    validate_dataframe_not_empty(df)
    meta = {
        "filename": resolved_name,
        "extension": ext,
        "size_bytes": len(raw_bytes),
        "raw_row_count": int(len(df)),
        "columns": [str(c) for c in df.columns],
    }
    logger.info("Loaded dataset '%s' (%d rows, %d cols)", resolved_name, len(df), len(df.columns))
    return df, meta


def detect_text_column(df: pd.DataFrame) -> str:
    """Heuristically identify the primary text column in a DataFrame."""
    validate_dataframe_not_empty(df)
    lower_map = {str(col).strip().lower(): str(col) for col in df.columns}
    for candidate in PREFERRED_TEXT_COLUMNS:
        if candidate in lower_map:
            return lower_map[candidate]

    # Fallback: choose object/string column with highest average non-null length
    best_col = str(df.columns[0])
    best_avg_len = -1.0
    for col in df.columns:
        series = df[col]
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            non_null = series.dropna().astype(str)
            avg_len = float(non_null.str.len().mean()) if len(non_null) > 0 else 0.0
            if avg_len > best_avg_len:
                best_avg_len = avg_len
                best_col = str(col)
    return best_col


def prepare_ingested_dataframe(
    df: pd.DataFrame,
    text_column: str,
    dataset_name: str = "uploaded_dataset",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Normalize schema, assign unique record_id, and preserve original_text."""
    validate_text_column(df, text_column)
    out = df.copy()

    # Preserve or generate unique record_id
    if "record_id" in out.columns and out["record_id"].notna().all() and out["record_id"].astype(str).is_unique:
        out["record_id"] = out["record_id"].astype(str)
    else:
        out["record_id"] = [f"REC-{i + 1:05d}" for i in range(len(out))]

    missing_mask = out[text_column].isna()
    missing_count = int(missing_mask.sum())

    # Preserve original uploaded text safely (convert NaN to empty string for downstream)
    out["original_text"] = out[text_column].where(~missing_mask, "").astype(str)
    out["was_missing_value"] = missing_mask.astype(bool)

    metadata = {
        "dataset_name": dataset_name,
        "text_column": text_column,
        "total_records": int(len(out)),
        "missing_values": missing_count,
        "columns": [str(c) for c in df.columns],
    }
    return out, metadata
