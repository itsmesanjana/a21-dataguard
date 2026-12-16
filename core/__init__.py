"""Core ML and data curation modules for A21 DataGuard."""

from core.curation_pipeline import CurationResult, run_curation_pipeline
from core.exact_duplicates import compute_text_hash, detect_exact_duplicates
from core.ingestion import detect_text_column, load_raw_dataset, prepare_ingested_dataframe
from core.language_detection import detect_languages_dataframe, detect_record_language
from core.length_filter import apply_length_filter, evaluate_text_length
from core.near_duplicates import detect_near_duplicates
from core.pii_detection import apply_pii_detection, scan_and_redact_pii
from core.preprocessing import clean_text, preprocess_dataframe
from core.quality_scoring import score_and_decide_dataframe
from core.toxicity_detection import detect_toxicity_dataframe

__all__ = [
    "CurationResult",
    "run_curation_pipeline",
    "compute_text_hash",
    "detect_exact_duplicates",
    "detect_text_column",
    "load_raw_dataset",
    "prepare_ingested_dataframe",
    "detect_languages_dataframe",
    "detect_record_language",
    "apply_length_filter",
    "evaluate_text_length",
    "detect_near_duplicates",
    "apply_pii_detection",
    "scan_and_redact_pii",
    "clean_text",
    "preprocess_dataframe",
    "score_and_decide_dataframe",
    "detect_toxicity_dataframe",
]
