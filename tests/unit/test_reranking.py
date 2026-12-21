"""Unit tests for reranking (Step 7): provider validation, retries, fallback.

No database, no network: the fake reranker and small stub rerankers drive every
branch. These pin the scoring, response validation and failure-classification
contracts the search service relies on.
"""

from __future__ import annotations

import math

import pytest

from app.core.config import get_settings
from app.rerankers.base import (
    RerankPermanentError,
    RerankResponseError,
    RerankTransientError,
)
from app.rerankers.fake import DeterministicFakeReranker
from app.search.reranking import RerankingService


# --------------------------------------------------------------- fake scorer
async def test_fake_reranker_scores_by_query_term_overlap() -> None:
    rr = DeterministicFakeReranker()
    # query terms: jwt, token
    docs = ["JWT token validation works", "unrelated queue text"]
    scores = await rr.rerank("JWT token", docs)
    assert len(scores) == 2
    assert scores[0] == pytest.approx(1.0)  # both terms present
    assert scores[1] == pytest.approx(0.0)


async def test_fake_reranker_override_marker() -> None:
    rr = DeterministicFakeReranker()
    scores = await rr.rerank("jwt", ["[rerank:0.9] whatever", "jwt jwt jwt"])
    assert scores[0] == pytest.approx(0.9)
    assert scores[1] == pytest.approx(1.0)


async def test_fake_reranker_empty_documents() -> None:
    rr = DeterministicFakeReranker()
    assert await rr.rerank("jwt", []) == []


# ------------------------------------------------------------ service validation
class _StubReranker:
    """Configurable stub returning whatever ``scores`` we set."""

    name = "stub"
    model = "stub-model"

    def __init__(self, scores, *, raises: Exception | None = None) -> None:
        self._scores = scores
        self._raises = raises
        self.calls = 0

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        self.calls += 1
        if self._raises is not None:
            raise self._raises
        return self._scores  # type: ignore[return-value]


async def test_valid_scores_pass_through_unchanged() -> None:
    svc = RerankingService(_StubReranker([0.1, 0.9, 0.5]), fallback_to_rrf=False)
    result = await svc.rerank("q", ["a", "b", "c"])
    assert result.scores == [0.1, 0.9, 0.5]
    assert result.fallback_used is False


async def test_missing_scores_rejected() -> None:
    svc = RerankingService(_StubReranker([0.1, 0.2]), fallback_to_rrf=False)
    with pytest.raises(RerankResponseError):
        await svc.rerank("q", ["a", "b", "c"])  # 3 docs, 2 scores


async def test_extra_scores_rejected() -> None:
    svc = RerankingService(_StubReranker([0.1, 0.2, 0.3]), fallback_to_rrf=False)
    with pytest.raises(RerankResponseError):
        await svc.rerank("q", ["a", "b"])


async def test_non_list_response_rejected() -> None:
    svc = RerankingService(_StubReranker("not a list"), fallback_to_rrf=False)
    with pytest.raises(RerankResponseError):
        await svc.rerank("q", ["a"])


async def test_nan_score_rejected() -> None:
    svc = RerankingService(_StubReranker([float("nan")]), fallback_to_rrf=False)
    with pytest.raises(RerankResponseError):
        await svc.rerank("q", ["a"])


async def test_infinite_score_rejected() -> None:
    svc = RerankingService(_StubReranker([float("inf")]), fallback_to_rrf=False)
    with pytest.raises(RerankResponseError):
        await svc.rerank("q", ["a"])


async def test_non_numeric_score_rejected() -> None:
    svc = RerankingService(_StubReranker(["0.5"]), fallback_to_rrf=False)
    with pytest.raises(RerankResponseError):
        await svc.rerank("q", ["a"])


async def test_bool_score_rejected() -> None:
    svc = RerankingService(_StubReranker([True]), fallback_to_rrf=False)
    with pytest.raises(RerankResponseError):
        await svc.rerank("q", ["a"])


def test_validate_rejects_non_finite_directly() -> None:
    with pytest.raises(RerankResponseError):
        RerankingService._validate([math.inf], expected_count=1)
    with pytest.raises(RerankResponseError):
        RerankingService._validate([math.nan], expected_count=1)


# ------------------------------------------------------------ empty candidate set
async def test_empty_candidates_returns_empty_without_calling_provider() -> None:
    stub = _StubReranker([])
    svc = RerankingService(stub, fallback_to_rrf=False)
    result = await svc.rerank("q", [])
    assert result.scores == []
    assert result.fallback_used is False
    assert stub.calls == 0  # provider never called for an empty set


async def test_one_candidate() -> None:
    svc = RerankingService(_StubReranker([0.42]), fallback_to_rrf=False)
    result = await svc.rerank("q", ["only"])
    assert result.scores == [0.42]


# ----------------------------------------------------- failure classification
async def test_transient_failure_is_retried_once_then_succeeds() -> None:
    class Reranker:
        name = "flaky"
        model = "m"

        def __init__(self) -> None:
            self.calls = 0

        async def rerank(self, query, documents):  # noqa: ANN001
            self.calls += 1
            if self.calls == 1:
                raise RerankTransientError("timeout")
            return [0.7] * len(documents)

    rr = Reranker()
    svc = RerankingService(rr, fallback_to_rrf=False)
    result = await svc.rerank("q", ["a", "b"])
    assert result.scores == [0.7, 0.7]
    assert result.fallback_used is False
    assert rr.calls == 2  # exactly one retry


async def test_persistent_transient_falls_back_to_rrf_when_enabled() -> None:
    stub = _StubReranker([], raises=RerankTransientError("429"))
    svc = RerankingService(stub, fallback_to_rrf=True)
    result = await svc.rerank("q", ["a", "b", "c"])
    assert result.fallback_used is True
    assert result.scores == [0.0, 0.0, 0.0]  # zero scores; caller keeps RRF order
    assert stub.calls == 2  # one retry occurred before falling back


async def test_persistent_transient_raises_when_fallback_disabled() -> None:
    stub = _StubReranker([], raises=RerankTransientError("503"))
    svc = RerankingService(stub, fallback_to_rrf=False)
    with pytest.raises(RerankTransientError):
        await svc.rerank("q", ["a"])
    assert stub.calls == 2  # still exactly one retry, then surface


async def test_permanent_failure_not_retried_and_propagates() -> None:
    stub = _StubReranker([], raises=RerankPermanentError("bad key"))
    svc = RerankingService(stub, fallback_to_rrf=True)
    with pytest.raises(RerankPermanentError):
        await svc.rerank("q", ["a"])
    assert stub.calls == 1, "permanent errors must not be retried or fall back"


async def test_malformed_response_not_retried_and_propagates() -> None:
    stub = _StubReranker([0.1], raises=None)  # wrong count for 2 docs
    svc = RerankingService(stub, fallback_to_rrf=True)
    with pytest.raises(RerankResponseError):
        await svc.rerank("q", ["a", "b"])
    assert stub.calls == 1, "invalid output is deterministic; no retry/fallback"


# ------------------------------------------------------------- config defaults
def test_rerank_settings_defaults() -> None:
    s = get_settings()
    assert s.RERANK_PROVIDER in ("fake", "cohere")
    assert s.RERANK_CANDIDATE_LIMIT >= 1
    assert s.RERANK_TIMEOUT_SECONDS > 0
    assert isinstance(s.RERANK_FALLBACK_TO_RRF, bool)
