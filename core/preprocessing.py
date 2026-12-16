"""Text cleaning and traceable preprocessing module."""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass
from typing import List

import pandas as pd

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
REPEATED_CHAR_RE = re.compile(r"(.)\1{4,}")
# Control / replacement / zero-width chars (excluding standard newline/tab)
INVALID_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd\u200b-\u200d\ufeff]")


@dataclass
class PreprocessResult:
    original_text: str
    cleaned_text: str
    is_empty: bool
    has_html: bool
    has_urls: bool
    invalid_char_count: int
    repeated_char_sequences: int
    transformations: List[str]


def clean_text(
    raw_text: str | None,
    remove_html: bool = True,
    normalize_urls: bool = True,
    url_replacement: str = "[URL]",
) -> PreprocessResult:
    """Clean a single text record while preserving original_text and tracing steps."""
    original = "" if raw_text is None else str(raw_text)
    text = original
    traces: List[str] = []

    # 1. Unicode normalization (NFC)
    normalized_unicode = unicodedata.normalize("NFC", text)
    if normalized_unicode != text:
        traces.append("unicode_nfc")
    text = normalized_unicode

    # 2. Invalid / control character detection & removal
    invalid_matches = INVALID_CHAR_RE.findall(text)
    invalid_count = len(invalid_matches)
    if invalid_count > 0:
        text = INVALID_CHAR_RE.sub("", text)
        traces.append(f"removed_invalid_chars({invalid_count})")

    # 3. HTML entity unescape + tag removal
    has_html = bool(HTML_TAG_RE.search(text))
    if remove_html and has_html:
        text = html.unescape(text)
        text = HTML_TAG_RE.sub(" ", text)
        traces.append("removed_html")

    # 4. URL detection & handling
    has_urls = bool(URL_RE.search(text))
    if normalize_urls and has_urls:
        text = URL_RE.sub(url_replacement, text)
        traces.append("normalized_urls")

    # 5. Repeated character detection & collapsing (e.g. "sooooo" -> "soo")
    repeated_matches = list(REPEATED_CHAR_RE.finditer(text))
    repeated_count = len(repeated_matches)
    if repeated_count > 0:
        text = REPEATED_CHAR_RE.sub(r"\1\1\1", text)
        traces.append(f"collapsed_repeated_chars({repeated_count})")

    # 6. Whitespace normalization
    collapsed = WHITESPACE_RE.sub(" ", text).strip()
    if collapsed != text:
        traces.append("normalized_whitespace")
    text = collapsed

    is_empty = len(text) == 0
    if is_empty:
        traces.append("empty_after_cleaning")

    return PreprocessResult(
        original_text=original,
        cleaned_text=text,
        is_empty=is_empty,
        has_html=has_html,
        has_urls=has_urls,
        invalid_char_count=invalid_count,
        repeated_char_sequences=repeated_count,
        transformations=traces,
    )


def preprocess_dataframe(
    df: pd.DataFrame,
    source_col: str = "original_text",
    remove_html: bool = True,
    normalize_urls: bool = True,
    url_replacement: str = "[URL]",
) -> pd.DataFrame:
    """Apply clean_text across a DataFrame while preserving original_text."""
    out = df.copy()
    results = [
        clean_text(
            val,
            remove_html=remove_html,
            normalize_urls=normalize_urls,
            url_replacement=url_replacement,
        )
        for val in out[source_col].tolist()
    ]

    out["cleaned_text"] = [r.cleaned_text for r in results]
    out["is_empty"] = [r.is_empty for r in results]
    out["has_html"] = [r.has_html for r in results]
    out["has_urls"] = [r.has_urls for r in results]
    out["invalid_char_count"] = [r.invalid_char_count for r in results]
    out["repeated_char_count"] = [r.repeated_char_sequences for r in results]
    out["preprocessing_trace"] = [", ".join(r.transformations) if r.transformations else "none" for r in results]
    return out
