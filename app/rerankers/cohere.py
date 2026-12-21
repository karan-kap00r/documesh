"""Cohere-compatible reranker provider (raw HTTP, no SDK).

Cohere exposes a cross-encoder rerank API at ``/v2/rerank`` that returns, for each
document, a ``relevance_score`` and the original ``index``. This provider
translates that response into a *positionally aligned* ``list[float]`` (index ``i``
= score for ``documents[i]``) and never leaks provider-specific errors.

Failure mapping (no internal retries — the reranking service owns retry policy):

=====================  ============================
HTTP status            Raised
=====================  ============================
408, 425, 429, 5xx     :class:`RerankTransientError`
401, 403, 400, 404, 422 :class:`RerankPermanentError`
timeout / connect err  :class:`RerankTransientError`
malformed body         :class:`RerankResponseError`
=====================  ============================

The API key is stored privately and never logged.
"""

from __future__ import annotations

import httpx
import structlog

from app.rerankers.base import (
    Reranker,
    RerankPermanentError,
    RerankResponseError,
    RerankTransientError,
)

logger = structlog.get_logger(__name__)

_TRANSIENT_STATUS = {408, 425, 429, 500, 502, 503, 504}
_PERMANENT_STATUS = {400, 401, 403, 404, 422}


class CohereReranker(Reranker):
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float,
        base_url: str = "https://api.cohere.com",
    ) -> None:
        if not api_key:
            raise RerankPermanentError("RERANK_API_KEY is not configured.")
        self.name = "cohere"
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._api_key = api_key
        self._client = httpx.AsyncClient(
            timeout=self._timeout,
            headers={"Authorization": f"Bearer {self._api_key}"},
        )

    async def close(self) -> None:
        """Release the underlying connection pool."""
        await self._client.aclose()

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []

        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),  # always score every candidate
        }
        try:
            response = await self._client.post(
                f"{self._base_url}/v2/rerank",
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise RerankTransientError(
                f"Rerank request timed out after {self._timeout}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise RerankTransientError("Rerank request failed (network).") from exc

        if response.status_code in _TRANSIENT_STATUS:
            raise RerankTransientError(
                f"Reranker unavailable (HTTP {response.status_code})."
            )
        if response.status_code in _PERMANENT_STATUS:
            raise RerankPermanentError(
                f"Rerank request rejected (HTTP {response.status_code})."
            )
        if response.status_code != 200:
            raise RerankTransientError(
                f"Unexpected rerank response (HTTP {response.status_code})."
            )

        try:
            body = response.json()
            results = body["results"]
            # Scatter results back into a positional list. Unknown/missing index
            # is a malformed response; the service will re-validate shapes too.
            scores: list[float | None] = [None] * len(documents)
            for item in results:
                index = int(item["index"])
                if index < 0 or index >= len(documents):
                    raise RerankResponseError("Reranker returned an out-of-range index.")
                if scores[index] is not None:
                    raise RerankResponseError("Reranker returned a duplicate index.")
                scores[index] = float(item["relevance_score"])
            if any(s is None for s in scores):
                raise RerankResponseError("Reranker omitted a document's score.")
            return [s for s in scores if s is not None]
        except (KeyError, TypeError, ValueError) as exc:
            raise RerankResponseError(
                "Reranker returned a malformed payload."
            ) from exc
