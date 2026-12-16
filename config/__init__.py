"""Configuration package for A21 DataGuard."""

from config.settings import (
    DOMAIN_DESCRIPTIONS,
    SUPPORTED_LANGUAGES,
    AppSettings,
    PipelineConfig,
    QualityWeights,
    get_settings,
)

__all__ = [
    "AppSettings",
    "PipelineConfig",
    "QualityWeights",
    "DOMAIN_DESCRIPTIONS",
    "SUPPORTED_LANGUAGES",
    "get_settings",
]
