"""Automated Streamlit UI rendering and journey tests using AppTest."""

from __future__ import annotations

import pandas as pd
from streamlit.testing.v1 import AppTest


def _assert_no_raw_html_in_text_elements(at: AppTest) -> None:
    """Verify no CommonMark code-block-escaped HTML tags appear in rendered text/code blocks."""
    for code_el in at.code:
        val = str(code_el.value)
        assert "<div" not in val and "<h1" not in val and "<span" not in val, f"Raw HTML leaked into code block: {val}"
    for text_el in at.text:
        val = str(text_el.value)
        assert "<div" not in val and "<h1" not in val, f"Raw HTML leaked into text element: {val}"


def test_app_boots_and_renders_cleanly():
    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception
    _assert_no_raw_html_in_text_elements(at)


def test_all_pages_render_without_exceptions_in_empty_state():
    page_files = [
        "pages/overview.py",
        "pages/upload_dataset.py",
        "pages/curation_pipeline.py",
        "pages/record_inspector.py",
        "pages/quality_report.py",
        "pages/benchmark_lab.py",
        "pages/dataset_versions.py",
        "pages/settings.py",
    ]
    for page in page_files:
        at = AppTest.from_file("app.py", default_timeout=20)
        at.run()
        at.switch_page(page).run()
        assert not at.exception, f"Exception on {page}: {at.exception}"
        _assert_no_raw_html_in_text_elements(at)


def test_end_to_end_sample_curation_inspector_report_benchmark():
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()

    # Load sample dataset on Overview empty-state button
    at.switch_page("pages/overview.py").run()
    load_btns = [b for b in at.button if "Load Sample Dataset" in b.label]
    assert load_btns, "Expected Load Sample Dataset button on Overview empty state"
    load_btns[0].click().run()
    assert not at.exception
    assert at.session_state["raw_df"] is not None

    # Navigate to Curation Pipeline, set small slice & offline fallback, and run
    at.switch_page("pages/curation_pipeline.py").run()
    assert not at.exception
    at.slider[3].set_value(50).run()  # max_rows_to_run slider
    offline_cbs = [c for c in at.checkbox if "Offline Fallback" in c.label]
    assert offline_cbs
    offline_cbs[0].check().run()

    start_btns = [b for b in at.button if b.label == "Start Curation"]
    assert start_btns
    start_btns[0].click().run()
    assert not at.exception
    assert at.session_state["curation_result"] is not None

    # Verify Record Inspector, Quality Report, Benchmark Lab, and Dataset Versions
    for page in [
        "pages/record_inspector.py",
        "pages/quality_report.py",
        "pages/benchmark_lab.py",
        "pages/dataset_versions.py",
    ]:
        at.switch_page(page).run()
        assert not at.exception, f"Exception on {page} after curation: {at.exception}"
        _assert_no_raw_html_in_text_elements(at)
