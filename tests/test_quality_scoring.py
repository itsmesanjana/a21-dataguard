"""Tests for explainable quality scoring, weight normalization, and curation decisions."""

import pandas as pd

from config.settings import PipelineConfig, QualityWeights
from core.quality_scoring import score_and_decide_dataframe


def test_weight_normalization():
    w = QualityWeights(
        language_suitability=3,
        length_suitability=1,
        content_completeness=2,
        readability=2,
        toxicity_safety=1,
        uniqueness=1,
    )
    norm = w.normalized(include_domain=False)
    assert abs(sum(norm.values()) - 100.0) < 1e-6
    assert abs(norm["language_suitability"] - 30.0) < 1e-6


def test_scoring_and_hard_exclusions():
    cfg = PipelineConfig()
    df = pd.DataFrame(
        [
            {
                "record_id": "CLEAN-1",
                "cleaned_text": "Gradient descent iteratively updates model parameters in the opposite direction of the loss gradient.",
                "is_empty": False,
                "word_count": 14,
                "language_status": "match",
                "length_status": "valid",
                "toxicity_score": 0.01,
                "is_toxic": False,
                "needs_toxicity_review": False,
                "is_exact_duplicate": False,
                "is_near_duplicate": False,
                "is_semantically_similar_useful": False,
                "has_html": False,
                "invalid_char_count": 0,
                "repeated_char_count": 0,
                "pii_detected": False,
                "domain_relevance_score": 0.0,
            },
            {
                "record_id": "TOXIC-1",
                "cleaned_text": "You are an absolute idiot and your code is pathetic garbage.",
                "is_empty": False,
                "word_count": 11,
                "language_status": "match",
                "length_status": "valid",
                "toxicity_score": 0.92,
                "is_toxic": True,
                "needs_toxicity_review": False,
                "is_exact_duplicate": False,
                "is_near_duplicate": False,
                "is_semantically_similar_useful": False,
                "has_html": False,
                "invalid_char_count": 0,
                "repeated_char_count": 0,
                "pii_detected": False,
                "domain_relevance_score": 0.0,
            },
            {
                "record_id": "EMPTY-1",
                "cleaned_text": "",
                "is_empty": True,
                "word_count": 0,
                "language_status": "empty",
                "length_status": "empty",
                "toxicity_score": 0.0,
                "is_toxic": False,
                "needs_toxicity_review": False,
                "is_exact_duplicate": False,
                "is_near_duplicate": False,
                "is_semantically_similar_useful": False,
                "has_html": False,
                "invalid_char_count": 0,
                "repeated_char_count": 0,
                "pii_detected": False,
                "domain_relevance_score": 0.0,
            },
        ]
    )

    out, stats = score_and_decide_dataframe(df, cfg)
    assert out.loc[0, "final_decision"] == "Keep"
    assert out.loc[0, "quality_score"] >= 85.0
    assert out.loc[1, "final_decision"] == "Reject"
    assert "Toxicity" in out.loc[1, "decision_reason"]
    assert out.loc[2, "final_decision"] == "Reject"
    assert out.loc[2, "quality_score"] == 0.0
    assert stats["decision_counts"]["Keep"] == 1
