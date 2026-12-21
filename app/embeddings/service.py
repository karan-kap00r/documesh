"""Embedding service: batching, provider calls, validation.

This is the only place that knows how to turn a list of chunk texts into
validated vectors. It holds **no database session** — the caller persists the
results in its own short transaction. That is what keeps network latency out of
any open DB transaction.

Ordering guarantee: the returned list is positionally aligned with ``texts``.
Batches are concatenated in order and the final length is asserted, so a
provider returning short/long output can never silently shift assignments.
"""

from __future__ import annotations

import time

import structlog

from app.embeddings.base import EmbeddingProvider
from app.embeddings.validator import validate_embeddings

logger = structlog.get_logger(__name__)


class EmbeddingService:
    def __init__(self, provider: EmbeddingProvider, *, batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.provider = provider
        self.batch_size = batch_size

    @property
    def provider_name(self) -> str:
        return self.provider.name

    @property
    def model(self) -> str:
        return self.provider.model

    @property
    def dimension(self) -> int:
        return self.provider.dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed ``texts`` in batches, preserving order exactly."""
        if not texts:
            return []

        started = time.perf_counter()
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        logger.info(
            "embedding_started",
            chunk_count=len(texts),
            batch_size=self.batch_size,
            batch_count=total_batches,
            embedding_provider=self.provider.name,
            embedding_model=self.provider.model,
        )

        vectors: list[list[float]] = []
        for batch_number, start in enumerate(range(0, len(texts), self.batch_size), 1):
            batch = texts[start : start + self.batch_size]
            batch_started = time.perf_counter()

            logger.debug(
                "embedding_batch_started",
                batch_number=batch_number,
                batch_count=total_batches,
                batch_size=len(batch),
            )
            raw = await self.provider.embed(batch)
            validated = validate_embeddings(
                raw,
                expected_count=len(batch),
                expected_dimension=self.provider.dimension,
            )
            vectors.extend(validated)

            logger.debug(
                "embedding_batch_completed",
                batch_number=batch_number,
                batch_count=total_batches,
                batch_size=len(batch),
                duration_ms=round((time.perf_counter() - batch_started) * 1000, 2),
            )

        # Defensive: validation already guarantees this per batch, but a single
        # assertion at the end makes any future batching change fail loudly.
        if len(vectors) != len(texts):
            from app.embeddings.base import EmbeddingResponseError

            raise EmbeddingResponseError(
                f"Embedded {len(vectors)} texts but expected {len(texts)}."
            )

        logger.info(
            "embedding_completed",
            chunk_count=len(texts),
            batch_count=total_batches,
            embedding_provider=self.provider.name,
            embedding_model=self.provider.model,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return vectors
