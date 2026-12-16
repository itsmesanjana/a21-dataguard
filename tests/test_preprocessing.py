"""Tests for text cleaning, normalization, and preprocessing traceability."""

import pandas as pd

from core.preprocessing import clean_text, preprocess_dataframe


def test_clean_text_preserves_original_and_traces():
    raw = "  <p>Hello   world!</p> Visit https://example.com/a?b=1   nowwwwwww\x00  "
    res = clean_text(raw, remove_html=True, normalize_urls=True)
    assert res.original_text == raw
    assert "<p>" not in res.cleaned_text
    assert "[URL]" in res.cleaned_text
    assert "nowww" in res.cleaned_text and "nowwwwwww" not in res.cleaned_text
    assert res.has_html is True
    assert res.has_urls is True
    assert res.invalid_char_count == 1
    assert "removed_html" in res.transformations
    assert "normalized_urls" in res.transformations


def test_empty_detection_and_dataframe_preprocessing():
    df = pd.DataFrame({"record_id": ["R1", "R2"], "original_text": ["   \n\t ", "Clean text here."]})
    out = preprocess_dataframe(df)
    assert bool(out.loc[0, "is_empty"]) is True
    assert bool(out.loc[1, "is_empty"]) is False
    assert out.loc[1, "cleaned_text"] == "Clean text here."
