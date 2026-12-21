"""Evaluation harness package (Step 10).

Pure, deterministic metric code lives in :mod:`app.evaluation.metrics`; the CLI
driver that runs it against a real database is ``scripts/evaluate_rag.py``.
"""

from app.evaluation.metrics import (
    AnswerReport,
    CitationScore,
    EvalQuery,
    QueryScore,
    RetrievalReport,
    format_answer_report,
    format_retrieval_report,
    score_answers,
    score_retrieval,
)

__all__ = [
    "AnswerReport",
    "CitationScore",
    "EvalQuery",
    "QueryScore",
    "RetrievalReport",
    "format_answer_report",
    "format_retrieval_report",
    "score_answers",
    "score_retrieval",
]
