"""Unit tests for the evaluation metrics (Step 10) — pure functions, no DB."""

from __future__ import annotations

import pytest

from app.evaluation.metrics import (
    EvalQuery,
    format_answer_report,
    format_retrieval_report,
    score_answers,
    score_retrieval,
)


def _queries() -> list[EvalQuery]:
    return [
        EvalQuery("q1", {10}, ("signature",)),
        EvalQuery("q2", {20, 21}),
        EvalQuery("q3", {30}, ("expiry",)),
    ]


# --------------------------------------------------------------- retrieval
def test_perfect_ranking_scores_one() -> None:
    ranked = {"q1": [10], "q2": [20, 21], "q3": [30]}
    report = score_retrieval(_queries(), ranked, k=5)
    assert report.hit_rate == 1.0
    assert report.mean_recall == 1.0
    assert report.mrr == 1.0
    assert report.query_count == 3


def test_missing_result_scores_zero() -> None:
    ranked = {"q1": [10], "q2": [99, 98], "q3": [30]}
    report = score_retrieval(_queries(), ranked, k=5)
    q2 = next(s for s in report.per_query if s.query == "q2")
    assert q2.hit is False
    assert q2.recall == 0.0
    assert q2.reciprocal_rank == 0.0
    assert report.hit_rate == pytest.approx(2 / 3)


def test_mrr_uses_first_hit_position() -> None:
    # q1 gold doc 10 is at position 3 -> RR = 1/3.
    ranked = {"q1": [1, 2, 10]}
    report = score_retrieval([EvalQuery("q1", {10})], ranked, k=5)
    assert report.mrr == pytest.approx(1 / 3)


def test_recall_partial_when_one_of_two_found() -> None:
    ranked = {"q2": [20, 99]}
    report = score_retrieval([EvalQuery("q2", {20, 21})], ranked, k=5)
    assert report.mean_recall == pytest.approx(0.5)


def test_k_truncates_ranking() -> None:
    # Gold doc only appears beyond k -> not counted.
    ranked = {"q1": [1, 2, 10]}
    report = score_retrieval([EvalQuery("q1", {10})], ranked, k=2)
    assert report.hit_rate == 0.0
    assert report.mrr == 0.0


def test_missing_query_key_counts_as_zero() -> None:
    report = score_retrieval([EvalQuery("absent", {1})], {}, k=5)
    assert report.hit_rate == 0.0
    assert report.mean_recall == 0.0


def test_empty_query_set() -> None:
    report = score_retrieval([], {}, k=5)
    assert report.query_count == 0
    assert report.hit_rate == 0.0


def test_k_must_be_positive() -> None:
    with pytest.raises(ValueError):
        score_retrieval([], {}, k=0)


# --------------------------------------------------------------- answers
def test_answers_valid_citations_full_coverage() -> None:
    answers = {
        "q1": ("Claim about signature [S1].", ["S1"]),
        "q2": ("Claim [S1][S2].", ["S1", "S2"]),
        "q3": ("Claim about expiry [S1].", ["S1"]),
    }
    report = score_answers(_queries(), answers)
    assert report.mean_coverage == 1.0
    assert report.fabrication_rate == 0.0
    # q1 and q3 have expected terms; both present.
    assert report.term_recall == 1.0


def test_answers_detect_fabrication_and_missing_terms() -> None:
    answers = {
        "q1": ("Claim [S99].", ["S1"]),
        "q2": ("Claim [S1].", ["S1"]),
        "q3": ("Claim [S1].", ["S1"]),
    }
    report = score_answers(_queries(), answers)
    q1 = next(s for s in report.per_query if s.query == "q1")
    assert q1.fabricated == ["S99"]
    assert report.fabrication_rate == pytest.approx(1 / 3)
    # "signature" and "expiry" never appear -> term recall 0.
    assert report.term_recall == 0.0


def test_answers_missing_query_counted_as_empty_answer() -> None:
    report = score_answers([EvalQuery("absent", {1})], {})
    assert report.query_count == 1
    assert report.mean_coverage == 0.0


# --------------------------------------------------------------- formatting
def test_format_helpers_include_key_metrics() -> None:
    ret = format_retrieval_report(score_retrieval(_queries(), {"q1": [10]}, k=5))
    assert "hit@5" in ret and "MRR@5" in ret
    ans = format_answer_report(
        score_answers([EvalQuery("q1", {10})], {"q1": ("x [S1].", ["S1"])})
    )
    assert "fabrication_rate" in ans and "citation_coverage" in ans
