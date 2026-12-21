"""Unit tests for citation extraction/validation (Step 10).

Pure functions — no database, no provider, no network.
"""

from __future__ import annotations

from app.rag.citations import (
    CitationReport,
    extract_citations,
    validate_citations,
)


# --------------------------------------------------------------- extraction
def test_extract_returns_labels_in_first_seen_order_deduped() -> None:
    text = "Fact one [S2]. Fact two [S1]. Again [S2]. And [S10]."
    assert extract_citations(text) == ["S2", "S1", "S10"]


def test_extract_ignores_non_citation_brackets() -> None:
    text = "A [note] and [S1] and [12] and [s1]."
    assert extract_citations(text) == ["S1"]


def test_extract_none() -> None:
    assert extract_citations("no citations here") == []


# --------------------------------------------------------------- validation
def test_all_valid_citations() -> None:
    report = validate_citations("Answer [S1] and [S2].", ["S1", "S2"])
    assert report.cited == ["S1", "S2"]
    assert report.valid == ["S1", "S2"]
    assert report.fabricated == []
    assert report.is_valid is True
    assert report.sanitized_text == "Answer [S1] and [S2]."


def test_fabricated_labels_detected_and_stripped() -> None:
    report = validate_citations("Claim [S1] plus invented [S99].", ["S1", "S2"])
    assert report.valid == ["S1"]
    assert report.fabricated == ["S99"]
    assert report.is_valid is False
    assert "[S99]" not in report.sanitized_text
    assert "[S1]" in report.sanitized_text


def test_strip_false_keeps_text_unchanged() -> None:
    report = validate_citations("Claim [S99].", ["S1"], strip_fabricated=False)
    assert report.fabricated == ["S99"]
    assert report.is_valid is False
    assert report.sanitized_text == "Claim [S99]."


def test_stripping_tidies_whitespace_but_keeps_newlines() -> None:
    report = validate_citations("Line one [S99] end\nLine two.", ["S1"])
    # Removed reference must not leave a double space, and newlines survive.
    assert report.sanitized_text == "Line one end\nLine two."


def test_coverage_is_valid_over_supplied() -> None:
    report = validate_citations("Only [S1].", ["S1", "S2", "S3"])
    assert report.coverage == 1 / 3


def test_empty_supplied_labels_yield_zero_coverage() -> None:
    report = validate_citations("Nothing [S1].", [])
    assert report.coverage == 0.0
    assert report.fabricated == ["S1"]


def test_report_defaults_are_empty() -> None:
    report = CitationReport()
    assert report.cited == []
    assert report.valid == []
    assert report.fabricated == []
    assert report.is_valid is True
    assert report.coverage == 0.0
