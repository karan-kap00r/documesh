"""OpenAI-compatible embedding provider (raw HTTP, no SDK).

Uses ``httpx`` directly: the request shape is small and stable, this avoids an
extra SDK dependency, and it gives explicit control over timeouts.

Failure mapping (no internal retries — the job system owns backoff):

=====================  ============================
HTTP status            Raised
=====================  ============================
429, 500, 502, 503, 504 :class:`EmbeddingTransientError`
401, 403, 400, 404     :class:`EmbeddingPermanentError`
timeout / connect err  :class:`EmbeddingTransientError`
other non-200          :class:`EmbeddingTransientError`
malformed body         :class:`EmbeddingResponseError`
=====================  ============================
"""

from __future__ import annotations

import httpx
import structlog

from app.embeddings.base import (
    EmbeddingPermanentError,
    EmbeddingProvider,
    EmbeddingResponseError,
    EmbeddingTransientError,
)

logger = structlog.get_logger(__name__)

_TRANSIENT_STATUS = {408, 425, 429, 500, 502, 503, 504}
_PERMANENT_STATUS = {400, 401, 403, 404, 422}


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        dimension: int,
        timeout_seconds: float,
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        if not api_key:
            raise EmbeddingPermanentError("EMBEDDING_API_KEY is not configured.")
        self.name = "openai"
        self.model = model
        self.dimension = dimension
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        # The key is stored privately and never logged.
        self._api_key = api_key
        self._client = httpx.AsyncClient(
            timeout=self._timeout,
            headers={"Authorization": f"Bearer {self._api_key}"},
        )

    async def close(self) -> None:
        """Release the underlying connection pool."""
        await self._client.aclose()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        payload = {
            "model": self.model,
            "input": texts,
            # Ask the API for float output at full precision.
            "encoding_format": "float",
        }
        try:
            response = await self._client.post(
                f"{self._base_url}/embeddings",
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise EmbeddingTransientError(
                f"Embedding request timed out after {self._timeout}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingTransientError("Embedding request failed (network).") from exc

        if response.status_code in _TRANSIENT_STATUS:
            raise EmbeddingTransientError(
                f"Embedding provider unavailable (HTTP {response.status_code})."
            )
        if response.status_code in _PERMANENT_STATUS:
            raise EmbeddingPermanentError(
                f"Embedding request rejected (HTTP {response.status_code})."
            )
        if response.status_code != 200:
            raise EmbeddingTransientError(
                f"Unexpected embedding response (HTTP {response.status_code})."
            )

        try:
            body = response.json()
            data = body["data"]
            # The API may return items out of order; restore by `index`.
            ordered = sorted(data, key=lambda item: item["index"])
            return [list(item["embedding"]) for item in ordered]
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingResponseError(
                "Embedding provider returned a malformed payload."
            ) from exc
