"""Reranking service (Step 7): validate query embedding-free candidate rescoring.

Layering::

    Search Service → RerankerProvider (via create_reranker)
                         ↑
                       this service (validation, mapping, retries, fallback)

The service is deliberately **provider-independent**: it receives a ``Reranker``
from the factory and talks only to the protocol. It owns everything the provider
must not decide:

* **Validation** of the provider's response — exactly one finite score per input
  document, in the same order. Missing, extra, NaN/inf are rejected: a score is
  never silently attached to the wrong chunk.
* **Failure classification** — transient failures may be retried once, then (if
  configured) fall back to RRF; permanent failures surface immediately. There is
  no uncontrolled nesting: at most one retry happens here and nothing below retries.
* **Observability** — every call, retry and fallback is logged with the provider
  and model, but never document content.

Reranking never selects new candidates: it only rescores the ones supplied by
retrieval. That keeps visibility filtering the single responsibility of retrieval.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import structlog

from app.core.config import get_settings
from app.rerankers.base import (
    Reranker,
    RerankPermanentError,
    RerankResponseError,
    RerankTransientError,
)

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RerankResult:
    """Outcome of one rerank call over an aligned candidate list."""

    #: Relevance score per candidate, aligned 1:1 with the input order.
    scores: list[float]
    #: True when the provider was unavailable and the caller must use RRF order.
    fallback_used: bool
    rerank_provider: str
    rerank_model: str
    latency_ms: float


class RerankingService:
    def __init__(self, reranker: Reranker, *, fallback_to_rrf: bool | None = None) -> None:
        self.reranker = reranker
        self.fallback_to_rrf = (
            fallback_to_rrf
            if fallback_to_rrf is not None
            else get_settings().RERANK_FALLBACK_TO_RRF
        )

    async def rerank(self, query: str, documents: Sequence[str]) -> RerankResult:
        """Rescore ``documents`` against ``query``; return aligned scores.

        On a *transient* provider failure this performs **one** retry. If the retry
        also fails and ``fallback_to_rrf`` is enabled, it returns
        ``fallback_used=True`` with zero scores so the caller keeps the RRF
        ordering. Permanent failures always propagate — a misconfiguration must
        not masquerade as a working search.
        """
        started = time.perf_counter()

        if not documents:
            return RerankResult(
                scores=[],
                fallback_used=False,
                rerank_provider=self.reranker.name,
                rerank_model=self.reranker.model,
                latency_ms=0.0,
            )

        docs = list(documents)
        last_transient: RerankTransientError | None = None

        for attempt in (1, 2):
            try:
                raw = await self.reranker.rerank(query, docs)
                scores = self._validate(raw, expected_count=len(docs))
                latency = round((time.perf_counter() - started) * 1000, 2)
                logger.info(
                    "rerank_completed",
                    rerank_provider=self.reranker.name,
                    rerank_model=self.reranker.model,
                    candidate_count=len(docs),
                    attempt=attempt,
                    rerank_latency_ms=latency,
                )
                return RerankResult(
                    scores=scores,
                    fallback_used=False,
                    rerank_provider=self.reranker.name,
                    rerank_model=self.reranker.model,
                    latency_ms=latency,
                )
            except RerankTransientError as exc:
                last_transient = exc
                logger.warning(
                    "rerank_transient_failure",
                    rerank_provider=self.reranker.name,
                    rerank_model=self.reranker.model,
                    candidate_count=len(docs),
                    attempt=attempt,
                    error_code=type(exc).__name__,
                )
                # fall through to one retry
            except RerankResponseError as exc:
                # Malformed output is not retryable: the same request will fail the
                # same way. Surface it rather than silently reordering.
                logger.error(
                    "rerank_invalid_response",
                    rerank_provider=self.reranker.name,
                    rerank_model=self.reranker.model,
                    candidate_count=len(docs),
                    error_code=type(exc).__name__,
                )
                raise
            except RerankPermanentError as exc:
                logger.error(
                    "rerank_permanent_failure",
                    rerank_provider=self.reranker.name,
                    rerank_model=self.reranker.model,
                    candidate_count=len(docs),
                    error_code=type(exc).__name__,
                )
                raise

        latency = round((time.perf_counter() - started) * 1000, 2)
        if self.fallback_to_rrf:
            logger.warning(
                "rerank_fallback_to_rrf",
                rerank_provider=self.reranker.name,
                rerank_model=self.reranker.model,
                candidate_count=len(docs),
                fallback_used=True,
                reason=type(last_transient).__name__ if last_transient else "unknown",
                latency_ms=latency,
            )
            return RerankResult(
                scores=[0.0] * len(docs),
                fallback_used=True,
                rerank_provider=self.reranker.name,
                rerank_model=self.reranker.model,
                latency_ms=latency,
            )

        # Fallback disabled: the transient failure is surfaced explicitly.
        raise last_transient or RerankTransientError("Reranker unavailable.")

    @staticmethod
    def _validate(raw: object, *, expected_count: int) -> list[float]:
        """Coerce a provider response into ``expected_count`` finite floats.

        Rejects anything that could misattach a score: non-lists, wrong length,
        non-numeric / bool components, NaN, ±inf. No repair, no truncation.
        """
        if not isinstance(raw, list):
            raise RerankResponseError(
                f"Expected a list of scores, got {type(raw).__name__}."
            )
        if len(raw) != expected_count:
            raise RerankResponseError(
                f"Expected {expected_count} scores, got {len(raw)}."
            )

        scores: list[float] = []
        for index, value in enumerate(raw):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RerankResponseError(f"Score {index} is not numeric.")
            score = float(value)
            if not math.isfinite(score):
                raise RerankResponseError(f"Score {index} is not finite ({score!r}).")
            scores.append(score)
        return scores
