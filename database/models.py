"""SQLite schema definitions for A21 DataGuard."""

from __future__ import annotations

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    filename TEXT NOT NULL,
    text_column TEXT NOT NULL,
    total_records INTEGER NOT NULL,
    size_bytes INTEGER DEFAULT 0,
    is_synthetic INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS processing_runs (
    run_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    config_json TEXT NOT NULL,
    report_card_json TEXT NOT NULL,
    original_count INTEGER NOT NULL,
    curated_count INTEGER NOT NULL,
    review_count INTEGER NOT NULL,
    rejected_count INTEGER NOT NULL,
    avg_quality_score REAL NOT NULL,
    duration_seconds REAL NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id)
);

CREATE TABLE IF NOT EXISTS record_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    record_id TEXT NOT NULL,
    quality_score REAL NOT NULL,
    quality_category TEXT NOT NULL,
    detected_language TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    toxicity_score REAL NOT NULL,
    is_exact_duplicate INTEGER NOT NULL,
    is_near_duplicate INTEGER NOT NULL,
    near_dup_similarity REAL NOT NULL,
    automated_decision TEXT NOT NULL,
    final_decision TEXT NOT NULL,
    decision_reason TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES processing_runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_record_decisions_run
ON record_decisions(run_id, record_id);

CREATE TABLE IF NOT EXISTS human_overrides (
    override_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    record_id TEXT NOT NULL,
    automated_decision TEXT NOT NULL,
    override_decision TEXT NOT NULL,
    reviewer_note TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES processing_runs(run_id)
);

CREATE TABLE IF NOT EXISTS export_versions (
    version_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    curated_count INTEGER NOT NULL,
    raw_count INTEGER NOT NULL,
    curated_csv_path TEXT NOT NULL,
    curated_json_path TEXT NOT NULL,
    report_json_path TEXT NOT NULL,
    report_pdf_path TEXT DEFAULT '',
    config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES processing_runs(run_id)
);

CREATE TABLE IF NOT EXISTS saved_configs (
    config_name TEXT PRIMARY KEY,
    config_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""
