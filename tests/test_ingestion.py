"""Tests for CSV, JSON, TXT ingestion and validation."""

import io
import json
import pytest

from core.ingestion import detect_text_column, load_raw_dataset, prepare_ingested_dataframe
from utils.validators import ValidationError


def test_csv_ingestion_and_missing_values():
    csv_bytes = b"id,body,label\n1,Hello world this is a test record.,ok\n2,,missing\n"
    df, meta = load_raw_dataset(io.BytesIO(csv_bytes), filename="sample.csv")
    assert len(df) == 2
    assert meta["extension"] == ".csv"
    assert detect_text_column(df) == "body"

    prep, prep_meta = prepare_ingested_dataframe(df, text_column="body", dataset_name="csv_test")
    assert prep_meta["missing_values"] == 1
    assert prep.loc[1, "original_text"] == ""
    assert bool(prep.loc[1, "was_missing_value"]) is True
    assert prep["record_id"].is_unique


def test_json_ingestion_records_and_jsonl():
    payload = json.dumps([{"text": "First record"}, {"text": "Second record"}]).encode("utf-8")
    df, meta = load_raw_dataset(payload, filename="data.json")
    assert len(df) == 2
    assert meta["extension"] == ".json"

    jsonl = b'{"content": "Line one"}\n{"content": "Line two"}\n'
    df2, _ = load_raw_dataset(jsonl, filename="lines.json")
    assert len(df2) == 2
    assert detect_text_column(df2) == "content"


def test_empty_and_invalid_files():
    with pytest.raises(ValidationError):
        load_raw_dataset(b"", filename="empty.csv")

    with pytest.raises(ValidationError):
        load_raw_dataset(b"col1,col2\n", filename="headers_only.csv")

    with pytest.raises(ValidationError):
        load_raw_dataset(b"hello", filename="malware.exe")
