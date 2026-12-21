"""Reranker provider abstraction (Step 7).

Everything downstream (reranking service, search service) depends on this module
only — never on a provider SDK. Adding a provider means implementing the protocol
and registering it in ``factory.py``.

Retry policy: **providers do not retry.** Classification (retryable vs not) lives
in the reranking service, and the service performs at most *one* deliberate retry
for transient failures. Compound retries (provider × service × caller) are avoided
by keeping retry ownership in a single, observable layer.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.core.exceptions import DocuMeshError


class RerankError(DocuMeshError):
    """Base class for reranking failures."""

    code = "RERANK_ERROR"
    message = "Reranking failed."
    status_code = 500


class RerankTransientError(RerankError):
    """Retryable: timeout, rate limit, provider 5xx, temporary network failure."""

    code = "RERANK_TRANSIENT"
    message = "Reranker is temporarily unavailable."


class RerankPermanentError(RerankError):
    """Not retryable: bad credentials, unsupported model, malformed configuration."""

    code = "RERANK_PERMANENT"
    message = "Reranking request was rejected."


class RerankResponseError(RerankError):
    """Provider returned something we cannot trust (count/index/NaN)."""

    code = "RERANK_INVALID_RESPONSE"
    message = "Reranker returned an invalid response."


@runtime_checkable
class Reranker(Protocol):
    """Minimal reranking contract.

    ``name`` and ``model`` are read by the reranking service and logged so the
    reranker used for a response is always auditable.
    """

    name: str
    model: str

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        """Return one relevance score per document, aligned to ``documents``.

        The return value is **positionally aligned** with ``documents``: index
        ``i`` is the score for ``documents[i]``. Higher means more relevant. The
        service validates the shape (count, finiteness) and rejects malformed
        output rather than guessing a mapping.

        Implementations must raise :class:`RerankTransientError` or
        :class:`RerankPermanentError` rather than leaking provider-specific
        exceptions, and must not retry internally.
        """
        ...

    async def close(self) -> None:
        """Release any resources held by the provider (e.g. HTTP connections)."""
        ...
