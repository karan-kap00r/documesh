"""Deterministic fake reranker.

Used by:
* automated tests (no network, no credentials, reproducible scores)
* local development (``RERANK_PROVIDER=fake``, the default)

Scoring model — a simple, **deterministic lexical-overlap** heuristic:

``score = shared_terms / total_query_terms``   (in ``[0, 1]``; higher = better)

where a "shared term" is a token that appears in both the query and the document.
This is *not* a semantic cross-encoder; it exists so the reranking pipeline can be
exercised end-to-end and so tests can assert an exact, reproducible ordering.

The score also honours an optional per-document override:
``[rerank:0.9]`` anywhere in the text forces that exact score. Tests use this to
build hand-controlled rankings without depending on the heuristic.
"""

from __future__ import annotations

import math
import re

from app.rerankers.base import Reranker

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_OVERRIDE_RE = re.compile(r"\[rerank:\s*(-?\d+(?:\.\d+)?)\s*\]", re.IGNORECASE)


class DeterministicFakeReranker(Reranker):
    def __init__(self, *, model: str = "fake-reranker") -> None:
        self.name = "fake"
        self.model = model
        self.call_count = 0
        self.batch_sizes: list[int] = []

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        self.call_count += 1
        self.batch_sizes.append(len(documents))
        query_terms = self._terms(query)
        return [self._score(query_terms, doc) for doc in documents]

    def _terms(self, text: str) -> set[str]:
        return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1}

    def _score(self, query_terms: set[str], document: str) -> float:
        override = _OVERRIDE_RE.search(document)
        if override is not None:
            return float(override.group(1))

        if not query_terms:
            return 0.0
        doc_terms = self._terms(document)
        shared = len(query_terms & doc_terms)
        # Deterministic, finite, in [0, 1].
        score = shared / len(query_terms)
        return float(score) if math.isfinite(score) else 0.0

    async def close(self) -> None:
        pass
