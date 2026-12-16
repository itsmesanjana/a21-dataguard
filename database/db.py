"""SQLite database manager for persistent runs, overrides, configs, and exports."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import pandas as pd

from database.models import SCHEMA_SQL, SCHEMA_VERSION
from utils.logging_config import get_logger

logger = get_logger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DatabaseManager:
    """Thread-safe SQLite persistence layer for A21 DataGuard."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create tables safely and record schema version."""
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    def register_dataset(
        self,
        name: str,
        filename: str,
        text_column: str,
        total_records: int,
        size_bytes: int = 0,
        is_synthetic: bool = False,
        dataset_id: Optional[str] = None,
    ) -> str:
        ds_id = dataset_id or f"DS-{uuid.uuid4().hex[:10]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO datasets (dataset_id, name, filename, text_column, total_records, size_bytes, is_synthetic, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ds_id, name, filename, text_column, int(total_records), int(size_bytes), int(is_synthetic), _utc_now_iso()),
            )
        return ds_id

    def save_processing_run(
        self,
        dataset_id: str,
        dataset_name: str,
        config_dict: Dict[str, Any],
        report_card: Dict[str, Any],
        processed_df: pd.DataFrame,
        run_id: Optional[str] = None,
    ) -> str:
        rid = run_id or f"RUN-{uuid.uuid4().hex[:10]}"
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO processing_runs (
                    run_id, dataset_id, dataset_name, config_json, report_card_json,
                    original_count, curated_count, review_count, rejected_count,
                    avg_quality_score, duration_seconds, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    dataset_id,
                    dataset_name,
                    json.dumps(config_dict),
                    json.dumps(report_card),
                    int(report_card.get("original_record_count", len(processed_df))),
                    int(report_card.get("curated_record_count", 0)),
                    int(report_card.get("review_record_count", 0)),
                    int(report_card.get("rejected_record_count", 0)),
                    float(report_card.get("curated_avg_quality_score", 0.0)),
                    float(report_card.get("duration_seconds", 0.0)),
                    now,
                ),
            )

            rows = [
                (
                    rid,
                    str(getattr(r, "record_id", "")),
                    float(getattr(r, "quality_score", 0.0)),
                    str(getattr(r, "quality_category", "Poor")),
                    str(getattr(r, "detected_language", "unknown")),
                    int(getattr(r, "word_count", 0)),
                    float(getattr(r, "toxicity_score", 0.0)),
                    int(bool(getattr(r, "is_exact_duplicate", False))),
                    int(bool(getattr(r, "is_near_duplicate", False))),
                    float(getattr(r, "near_dup_similarity", 0.0)),
                    str(getattr(r, "automated_decision", "Review")),
                    str(getattr(r, "final_decision", "Review")),
                    str(getattr(r, "decision_reason", "")),
                )
                for r in processed_df.itertuples(index=False)
            ]
            conn.executemany(
                """
                INSERT INTO record_decisions (
                    run_id, record_id, quality_score, quality_category,
                    detected_language, word_count, toxicity_score,
                    is_exact_duplicate, is_near_duplicate, near_dup_similarity,
                    automated_decision, final_decision, decision_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        logger.info("Persisted processing run %s (%d record decisions)", rid, len(processed_df))
        return rid

    def list_processing_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT run_id, dataset_id, dataset_name, original_count, curated_count,
                       review_count, rejected_count, avg_quality_score, duration_seconds,
                       created_at, config_json, report_card_json
                FROM processing_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            )
            results = []
            for row in cur.fetchall():
                item = dict(row)
                item["config"] = json.loads(item.pop("config_json"))
                item["report_card"] = json.loads(item.pop("report_card_json"))
                results.append(item)
            return results

    def save_human_override(
        self,
        run_id: str,
        record_id: str,
        automated_decision: str,
        override_decision: str,
        reviewer_note: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO human_overrides (
                    run_id, record_id, automated_decision, override_decision, reviewer_note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, record_id, automated_decision, override_decision, reviewer_note, _utc_now_iso()),
            )
            conn.execute(
                """
                UPDATE record_decisions
                SET final_decision = ?
                WHERE run_id = ? AND record_id = ?
                """,
                (override_decision, run_id, record_id),
            )

    def get_overrides_for_run(self, run_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT override_id, run_id, record_id, automated_decision, override_decision, reviewer_note, created_at
                FROM human_overrides
                WHERE run_id = ?
                ORDER BY created_at DESC
                """,
                (run_id,),
            )
            return [dict(r) for r in cur.fetchall()]

    def save_export_version(
        self,
        run_id: str,
        dataset_name: str,
        raw_count: int,
        curated_count: int,
        curated_csv_path: str,
        curated_json_path: str,
        report_json_path: str,
        report_pdf_path: str,
        config_dict: Dict[str, Any],
        summary_dict: Dict[str, Any],
        version_id: Optional[str] = None,
    ) -> str:
        vid = version_id or f"VER-{uuid.uuid4().hex[:10]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO export_versions (
                    version_id, run_id, dataset_name, curated_count, raw_count,
                    curated_csv_path, curated_json_path, report_json_path, report_pdf_path,
                    config_json, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    vid,
                    run_id,
                    dataset_name,
                    int(curated_count),
                    int(raw_count),
                    str(curated_csv_path),
                    str(curated_json_path),
                    str(report_json_path),
                    str(report_pdf_path),
                    json.dumps(config_dict),
                    json.dumps(summary_dict),
                    _utc_now_iso(),
                ),
            )
        return vid

    def list_export_versions(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT version_id, run_id, dataset_name, curated_count, raw_count,
                       curated_csv_path, curated_json_path, report_json_path, report_pdf_path,
                       config_json, summary_json, created_at
                FROM export_versions
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            )
            out = []
            for row in cur.fetchall():
                item = dict(row)
                item["config"] = json.loads(item.pop("config_json"))
                item["summary"] = json.loads(item.pop("summary_json"))
                out.append(item)
            return out

    def save_config_preset(self, config_name: str, config_dict: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO saved_configs (config_name, config_json, updated_at)
                VALUES (?, ?, ?)
                """,
                (config_name, json.dumps(config_dict), _utc_now_iso()),
            )

    def load_config_preset(self, config_name: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT config_json FROM saved_configs WHERE config_name = ?",
                (config_name,),
            )
            row = cur.fetchone()
            return json.loads(row["config_json"]) if row else None
