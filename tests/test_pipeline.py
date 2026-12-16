"""End-to-end tests for pipeline orchestration, language/length/PII filters, exports, and SQLite."""

import pandas as pd

from config.settings import PipelineConfig
from core.curation_pipeline import run_curation_pipeline
from core.language_detection import detect_record_language
from core.length_filter import evaluate_text_length
from core.pii_detection import scan_and_redact_pii
from database.db import DatabaseManager
from utils.exporters import create_versioned_export_bundle


def test_language_length_and_pii_helpers():
    en = detect_record_language("Machine learning pipelines require clean and well-structured training data.", target_language="en")
    assert en["detected_language"] == "en"
    assert en["language_match"] is True

    es = detect_record_language("El aprendizaje automático requiere datos limpios para entrenar modelos.", target_language="en")
    assert es["detected_language"] == "es"
    assert es["language_status"] == "mismatch"

    short_len = evaluate_text_length("too short", min_chars=20, min_words=5)
    assert short_len["length_status"] == "too_short"
    assert short_len["passes_length_filter"] is False

    pii = scan_and_redact_pii("Email alice@example.com or call 555-019-2834.", redact=True)
    assert pii["pii_detected"] is True
    assert "[EMAIL]" in pii["redacted_text"]
    assert "[PHONE]" in pii["redacted_text"]


def test_pipeline_export_and_sqlite_persistence(tmp_path):
    df = pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4", "R5"],
            "original_text": [
                "Transformers use scaled dot-product self-attention to model token relationships across sequences.",
                "Transformers use scaled dot-product self-attention to model token relationships across sequences.",
                "   ",
                "ok",
                "You are an idiot and this garbage should be deleted immediately.",
            ],
        }
    )
    cfg = PipelineConfig(redact_pii=True)
    res = run_curation_pipeline(df, cfg, dataset_name="unit_test_ds", offline_mode=True)

    assert res.report_card["original_record_count"] == 5
    assert res.report_card["exact_duplicates_detected"] == 1
    assert res.report_card["empty_records"] == 1
    assert res.report_card["curated_record_count"] == 1

    # Exporters
    bundle = create_versioned_export_bundle(
        dataset_name="unit_test_ds",
        curated_df=res.curated_df,
        report_card=res.report_card,
        config_dict=cfg.to_dict(),
        export_dir=tmp_path / "exports",
    )
    for path in bundle.values():
        assert path.exists() and path.stat().st_size > 0

    # SQLite persistence & human override
    db = DatabaseManager(tmp_path / "test.db")
    ds_id = db.register_dataset("unit_test_ds", "test.csv", "original_text", len(df))
    run_id = db.save_processing_run(ds_id, "unit_test_ds", cfg.to_dict(), res.report_card, res.processed_df)
    runs = db.list_processing_runs()
    assert len(runs) == 1
    assert runs[0]["run_id"] == run_id

    db.save_human_override(run_id, "R4", "Review", "Keep", "Approved manually")
    overrides = db.get_overrides_for_run(run_id)
    assert len(overrides) == 1
    assert overrides[0]["override_decision"] == "Keep"

    ver_id = db.save_export_version(
        run_id=run_id,
        dataset_name="unit_test_ds",
        raw_count=5,
        curated_count=1,
        curated_csv_path=str(bundle["curated_csv"]),
        curated_json_path=str(bundle["curated_json"]),
        report_json_path=str(bundle["report_json"]),
        report_pdf_path=str(bundle["report_pdf"]),
        config_dict=cfg.to_dict(),
        summary_dict=res.report_card,
    )
    versions = db.list_export_versions()
    assert len(versions) == 1
    assert versions[0]["version_id"] == ver_id
