"""Evaluation harness (Step 10): deterministic, offline RAG quality metrics.

The harness scores the *retrieval* half of the pipeline against a labeled query
set. It is deliberately provider-independent and side-effect free: it consumes
already-produced ranking lists (or a callable that returns them) and computes
standard IR metrics. No database, embeddings model or network is required to run
the metric code — the script layer supplies results.

What is measured
----------------
For each query with a set of expected document ids (the "gold" set):

* **hit@k** — at least one expected document appears in the top ``k``.
* **recall@k** — fraction of expected documents found in the top ``k``.
* **MRR@k** — reciprocal rank of the first expected document (0 if none).

Aggregate metrics are the mean across queries. Citation quality (when an answer
text is supplied) is scored by the citation validator: valid / fabricated labels
and coverage.

This is **not** a benchmark of model quality — with the default ``fake``
providers the numbers are a regression signal (did a change break ranking?), not
a measure of real-world accuracy. Point it at real providers to compare runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.rag.citations import validate_citations


@dataclass(frozen=True, slots=True)
class EvalQuery:
    """One labeled evaluation example.

    ``expected_document_ids`` is the gold set of documents whose content should
    answer the query. ``expected_answer_terms`` (optional) are substrings that a
    correct grounded answer ought to contain — used for a cheap determinism check,
    not deep semantic grading.
    """

    query: str
    expected_document_ids: set[int]
    expected_answer_terms: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class QueryScore:
    """Per-query retrieval metrics at a given ``k``."""

    query: str
    hit: bool
    recall: float
    reciprocal_rank: float
    ranked_document_ids: list[int] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class RetrievalReport:
    """Aggregate retrieval metrics across a query set."""

    k: int
    query_count: int
    hit_rate: float
    mean_recall: float
    mrr: float
    per_query: list[QueryScore] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class CitationScore:
    """Citation quality for one answer."""

    query: str
    valid: list[str]
    fabricated: list[str]
    coverage: float
    answer_terms_found: int
    answer_terms_expected: int


@dataclass(frozen=True, slots=True)
class AnswerReport:
    """Aggregate citation/answer quality across a query set."""

    query_count: int
    mean_coverage: float
    fabrication_rate: float
    term_recall: float
    per_query: list[CitationScore] = field(default_factory=list)


def score_retrieval(
    queries: list[EvalQuery],
    ranked_document_ids_by_query: dict[str, list[int]],
    *,
    k: int,
) -> RetrievalReport:
    """Score a set of ranked document-id lists against the gold sets.

    ``ranked_document_ids_by_query`` maps a query string to the ordered list of
    document ids its retriever produced (best first). Missing queries contribute
    zeros so the aggregate always has a fixed denominator.
    """
    if k < 1:
        raise ValueError("k must be >= 1")

    scores: list[QueryScore] = []
    for example in queries:
        ranked = ranked_document_ids_by_query.get(example.query, [])[:k]
        expected = example.expected_document_ids
        found = [doc for doc in ranked if doc in expected]
        hit = bool(found)
        recall = (len(set(found)) / len(expected)) if expected else 0.0
        reciprocal_rank = 0.0
        for position, doc in enumerate(ranked, start=1):
            if doc in expected:
                reciprocal_rank = 1.0 / position
                break
        scores.append(
            QueryScore(
                query=example.query,
                hit=hit,
                recall=recall,
                reciprocal_rank=reciprocal_rank,
                ranked_document_ids=ranked,
            )
        )

    count = len(scores)
    return RetrievalReport(
        k=k,
        query_count=count,
        hit_rate=(sum(s.hit for s in scores) / count) if count else 0.0,
        mean_recall=(sum(s.recall for s in scores) / count) if count else 0.0,
        mrr=(sum(s.reciprocal_rank for s in scores) / count) if count else 0.0,
        per_query=scores,
    )


def score_answers(
    queries: list[EvalQuery],
    answers_by_query: dict[str, tuple[str, list[str]]],
    *,
    strip_fabricated: bool = True,
) -> AnswerReport:
    """Score citations and answer-term presence.

    ``answers_by_query`` maps a query to ``(answer_text, supplied_labels)`` — the
    labels are the ``S1..Sn`` handles actually given to the model for that query.
    """
    scores: list[CitationScore] = []
    for example in queries:
        answer, supplied = answers_by_query.get(example.query, ("", []))
        report = validate_citations(
            answer, supplied, strip_fabricated=strip_fabricated
        )
        expected_terms = example.expected_answer_terms
        found_terms = sum(1 for term in expected_terms if term.lower() in answer.lower())
        scores.append(
            CitationScore(
                query=example.query,
                valid=report.valid,
                fabricated=report.fabricated,
                coverage=report.coverage,
                answer_terms_found=found_terms,
                answer_terms_expected=len(expected_terms),
            )
        )

    count = len(scores)
    total_expected_terms = sum(s.answer_terms_expected for s in scores)
    total_found_terms = sum(s.answer_terms_found for s in scores)
    fabricated_queries = sum(1 for s in scores if s.fabricated)
    return AnswerReport(
        query_count=count,
        mean_coverage=(sum(s.coverage for s in scores) / count) if count else 0.0,
        fabrication_rate=(fabricated_queries / count) if count else 0.0,
        term_recall=(total_found_terms / total_expected_terms)
        if total_expected_terms
        else 0.0,
        per_query=scores,
    )


def format_retrieval_report(report: RetrievalReport) -> str:
    """Human-readable one-block summary (used by the CLI script)."""
    lines = [
        f"Retrieval evaluation (k={report.k}, queries={report.query_count})",
        f"  hit@{report.k}  : {report.hit_rate:.3f}",
        f"  recall@{report.k}: {report.mean_recall:.3f}",
        f"  MRR@{report.k}   : {report.mrr:.3f}",
    ]
    return "\n".join(lines)


def format_answer_report(report: AnswerReport) -> str:
    """Human-readable one-block summary (used by the CLI script)."""
    return "\n".join(
        [
            f"Answer evaluation (queries={report.query_count})",
            f"  mean_citation_coverage : {report.mean_coverage:.3f}",
            f"  fabrication_rate       : {report.fabrication_rate:.3f}",
            f"  answer_term_recall     : {report.term_recall:.3f}",
        ]
    )
