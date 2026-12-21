"""Embedding provider abstraction.

Everything downstream (embedding service, ingestion service, worker) depends on
this module only — never on a provider SDK. Adding a provider means
implementing the protocol and registering it in ``factory.py``.

Retry policy: **providers do not retry.** Backoff and attempt accounting are
owned exclusively by the Step 3 ingestion job system, which prevents compounded
retry loops (provider 5x × worker 5x = 25 attempts).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.core.exceptions import DocuMeshError


class EmbeddingError(DocuMeshError):
    """Base class for embedding failures."""

    code = "EMBEDDING_ERROR"
    message = "Embedding generation failed."
    status_code = 500


class EmbeddingTransientError(EmbeddingError):
    """Retryable: timeout, rate limit, 5xx, connection reset."""

    code = "EMBEDDING_TRANSIENT"
    message = "Embedding provider is temporarily unavailable."


class EmbeddingPermanentError(EmbeddingError):
    """Not retryable: bad credentials, unknown model, malformed request."""

    code = "EMBEDDING_PERMANENT"
    message = "Embedding request was rejected."


class EmbeddingResponseError(EmbeddingError):
    """Provider returned something we cannot trust (count/dimension/NaN)."""

    code = "EMBEDDING_INVALID_RESPONSE"
    message = "Embedding provider returned an invalid response."


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Minimal provider contract.

    ``name``, ``model`` and ``dimension`` are read by the embedding service and
    persisted alongside every vector so the vector space can always be
    identified after the fact.
    """

    name: str
    model: str
    dimension: int

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per input text, in the same order.

        Implementations must raise :class:`EmbeddingTransientError` or
        :class:`EmbeddingPermanentError` rather than leaking provider-specific
        exceptions, and must not retry internally.
        """
        ...

    async def close(self) -> None:
        """Release any resources held by the provider (e.g. HTTP connections)."""
        ...
