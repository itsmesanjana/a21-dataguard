"""Application and pipeline configuration for A21 DataGuard."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


SUPPORTED_LANGUAGES: Dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
    "nl": "Dutch",
    "hi": "Hindi",
    "zh-cn": "Chinese (Simplified)",
    "ja": "Japanese",
    "ko": "Korean",
    "ar": "Arabic",
}

DOMAIN_DESCRIPTIONS: Dict[str, str] = {
    "Education": (
        "Academic instruction, pedagogy, machine learning tutorials, "
        "computer science concepts, mathematics, science explanations, "
        "curriculum design, and structured learning materials."
    ),
    "Technology": (
        "Software engineering, cloud architecture, artificial intelligence, "
        "machine learning, cybersecurity, databases, APIs, DevOps, and "
        "computing systems."
    ),
    "Healthcare": (
        "Clinical medicine, patient care, medical diagnostics, pharmacology, "
        "public health, epidemiology, biomedical research, and healthcare "
        "informatics."
    ),
    "Finance": (
        "Financial markets, corporate accounting, risk management, banking, "
        "investment analysis, macroeconomic policy, credit scoring, and "
        "regulatory compliance."
    ),
}


@dataclass(frozen=True)
class AppSettings:
    """Environment-backed application settings."""

    app_name: str = os.getenv("A21_APP_NAME", "A21 DataGuard")
    app_subtitle: str = "Intelligent Training Data Quality Platform"
    env: str = os.getenv("A21_ENV", "development")
    log_level: str = os.getenv("A21_LOG_LEVEL", "INFO")

    project_root: Path = PROJECT_ROOT
    db_path: Path = PROJECT_ROOT / os.getenv("A21_DB_PATH", "data/a21_dataguard.db")
    processed_dir: Path = PROJECT_ROOT / os.getenv("A21_PROCESSED_DIR", "data/processed")
    exports_dir: Path = PROJECT_ROOT / os.getenv("A21_EXPORTS_DIR", "data/exports")
    sample_dir: Path = PROJECT_ROOT / os.getenv("A21_SAMPLE_DIR", "data/sample")

    max_upload_mb: int = _env_int("A21_MAX_UPLOAD_MB", 50)
    allowed_extensions: tuple[str, ...] = (".csv", ".json", ".txt")

    embedding_model_name: str = os.getenv("A21_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    toxicity_model_name: str = os.getenv("A21_TOXICITY_MODEL", "original")
    offline_mode: bool = _env_bool("A21_OFFLINE_MODE", False)

    def ensure_directories(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.sample_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class QualityWeights:
    """Configurable component weights for the 0-100 quality scoring engine."""

    language_suitability: float = 15.0
    length_suitability: float = 10.0
    content_completeness: float = 20.0
    readability: float = 15.0
    toxicity_safety: float = 20.0
    uniqueness: float = 20.0
    domain_relevance: float = 0.0  # Activated when domain scoring is enabled

    def normalized(self, include_domain: bool = False) -> Dict[str, float]:
        """Normalize weights so active components sum to 100.0."""
        raw = {
            "language_suitability": max(0.0, float(self.language_suitability)),
            "length_suitability": max(0.0, float(self.length_suitability)),
            "content_completeness": max(0.0, float(self.content_completeness)),
            "readability": max(0.0, float(self.readability)),
            "toxicity_safety": max(0.0, float(self.toxicity_safety)),
            "uniqueness": max(0.0, float(self.uniqueness)),
        }
        if include_domain:
            raw["domain_relevance"] = max(0.0, float(self.domain_relevance))
            if raw["domain_relevance"] == 0.0:
                raw["domain_relevance"] = 10.0

        total = sum(raw.values())
        if total <= 0:
            # Safe equal fallback if user zeroes all weights
            n = len(raw)
            return {k: 100.0 / n for k in raw}
        return {k: (v / total) * 100.0 for k, v in raw.items()}


@dataclass
class PipelineConfig:
    """User-configurable parameters for a curation pipeline run."""

    # Language filtering
    target_language: str = os.getenv("A21_TARGET_LANGUAGE", "en")
    allow_multiple_languages: bool = False
    allowed_languages: List[str] = field(default_factory=lambda: ["en"])
    min_language_confidence: float = 0.65

    # Length filtering
    min_chars: int = 30
    max_chars: int = 8000
    min_words: int = _env_int("A21_MIN_WORDS", 10)
    max_words: int = _env_int("A21_MAX_WORDS", 500)

    # Preprocessing
    remove_html: bool = True
    normalize_urls: bool = True
    url_replacement: str = "[URL]"

    # Deduplication
    detect_exact_duplicates: bool = True
    detect_near_duplicates: bool = True
    near_dup_threshold: float = _env_float("A21_NEAR_DUP_THRESHOLD", 0.88)
    useful_similar_low_threshold: float = 0.72
    embedding_batch_size: int = 64
    embedding_model_name: str = os.getenv("A21_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # Toxicity
    toxicity_threshold: float = _env_float("A21_TOXICITY_THRESHOLD", 0.50)
    toxicity_review_threshold: float = 0.30
    toxicity_batch_size: int = 32

    # Quality scoring & decision thresholds
    weights: QualityWeights = field(default_factory=QualityWeights)
    excellent_threshold: float = 90.0
    good_threshold: float = 75.0
    moderate_threshold: float = 50.0
    keep_score_threshold: float = 70.0
    review_score_threshold: float = 45.0

    # Bonus A: PII Detection & Redaction
    enable_pii_detection: bool = True
    redact_pii: bool = False

    # Bonus B: Domain Relevance
    enable_domain_relevance: bool = False
    target_domain: str = "Education"
    custom_domain_description: str = ""
    min_domain_relevance: float = 0.25

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "PipelineConfig":
        weights_data = data.get("weights")
        if isinstance(weights_data, dict):
            weights = QualityWeights(**weights_data)
        elif isinstance(weights_data, QualityWeights):
            weights = weights_data
        else:
            weights = QualityWeights()
        filtered = {k: v for k, v in data.items() if k != "weights" and hasattr(cls, k)}
        return cls(weights=weights, **filtered)


def get_settings() -> AppSettings:
    settings = AppSettings()
    settings.ensure_directories()
    return settings
