"""Deterministic fake embedding provider.

Used by:
* automated tests (no network, no credentials, reproducible vectors)
* local development (``EMBEDDING_PROVIDER=fake``, the default)

Vectors are derived from the text itself via SHA-256, so:

* identical text ⇒ identical vector (idempotency is observable)
* different text ⇒ different vector (ordering bugs become visible)
* values are always finite and in ``[-1, 1)``

This is **not** a semantic embedding. It exists so the pipeline can be
exercised end-to-end without an external dependency.
"""

from __future__ import annotations

import hashlib

from app.embeddings.base import EmbeddingProvider


class DeterministicFakeProvider(EmbeddingProvider):
    def __init__(self, *, model: str = "fake-deterministic", dimension: int = 1536) -> None:
        self.name = "fake"
        self.model = model
        self.dimension = dimension
        self.call_count = 0
        self.batch_sizes: list[int] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        self.batch_sizes.append(len(texts))
        return [self._vector_for(text) for text in texts]

    async def close(self) -> None:
        pass

    def _vector_for(self, text: str) -> list[float]:
        # Expand SHA-256 output deterministically to the required dimension.
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        out: list[float] = []
        counter = 0
        while len(out) < self.dimension:
            block = hashlib.sha256(digest + counter.to_bytes(4, "big")).digest()
            for byte in block:
                out.append((byte / 255.0) * 2.0 - 1.0)
                if len(out) == self.dimension:
                    break
            counter += 1
        return out
