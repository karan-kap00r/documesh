"""Gemini LLM provider (raw HTTP, no SDK).

Uses ``httpx`` directly against the Gemini ``generateContent`` REST endpoint:
the request shape is small and stable, this avoids an extra SDK dependency, and it
gives explicit control over timeouts. **All** Gemini-specific request/response
handling is isolated in this class — nothing else in the app knows about Gemini.

Mapping
-------
* provider-neutral ``Message`` list → Gemini ``system_instruction`` (system) +
  ``contents`` (user/assistant turns).
* Gemini ``candidates[0].content.parts[*].text`` → ``LLMResponse.text``.
* Gemini ``usageMetadata`` → normalized ``TokenUsage``.
* ``generationConfig`` carries ``maxOutputTokens`` and ``temperature`` so output
  length is bounded by configuration, never unbounded.

Failure mapping (no internal retries — ``LLMService`` owns retry policy):

=====================  ============================
HTTP status            Raised
=====================  ============================
408, 425, 429, 5xx     :class:`LLMTransientError`
400, 401, 403, 404, 422 :class:`LLMPermanentError`
timeout / connect err  :class:`LLMTransientError`
malformed / empty body :class:`LLMResponseError`
=====================  ============================

The API key is stored privately, sent as a header, and never logged.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import structlog

from app.llm.base import (
    LLMPermanentError,
    LLMProvider,
    LLMResponse,
    LLMResponseError,
    LLMTransientError,
    Message,
    TokenUsage,
)

logger = structlog.get_logger(__name__)

_TRANSIENT_STATUS = {408, 425, 429, 500, 502, 503, 504}
_PERMANENT_STATUS = {400, 401, 403, 404, 422}

_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiLLMProvider(LLMProvider):
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float,
        max_output_tokens: int,
        temperature: float,
        stream_idle_timeout_seconds: float = 30.0,
        base_url: str = _DEFAULT_BASE_URL,
    ) -> None:
        if not api_key:
            raise LLMPermanentError("LLM_API_KEY is not configured.")
        self.name = "gemini"
        self.model = model
        self._api_key = api_key  # never logged
        self._timeout = timeout_seconds
        self._stream_idle_timeout = stream_idle_timeout_seconds
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._base_url = base_url.rstrip("/")
        self._headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        self._client = httpx.AsyncClient(
            timeout=self._timeout,
            headers=self._headers,
        )

    async def close(self) -> None:
        """Release the underlying connection pool."""
        await self._client.aclose()

    def _build_payload(self, messages: list[Message]) -> dict[str, object]:
        system_parts = [m.content for m in messages if m.role == "system"]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
            if m.role in ("user", "assistant")
        ]
        payload: dict[str, object] = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": self._max_output_tokens,
                "temperature": self._temperature,
            },
        }
        if system_parts:
            payload["system_instruction"] = {
                "parts": [{"text": "\n\n".join(system_parts)}]
            }
        return payload

    async def generate(self, messages: list[Message]) -> LLMResponse:
        url = f"{self._base_url}/models/{self.model}:generateContent"
        try:
            response = await self._client.post(
                url,
                json=self._build_payload(messages),
            )
        except httpx.TimeoutException as exc:
            raise LLMTransientError(
                f"LLM request timed out after {self._timeout}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMTransientError("LLM request failed (network).") from exc

        if response.status_code in _TRANSIENT_STATUS:
            raise LLMTransientError(
                f"LLM provider unavailable (HTTP {response.status_code})."
            )
        if response.status_code in _PERMANENT_STATUS:
            raise LLMPermanentError(
                f"LLM request rejected (HTTP {response.status_code})."
            )
        if response.status_code != 200:
            raise LLMTransientError(
                f"Unexpected LLM response (HTTP {response.status_code})."
            )

        try:
            body = response.json()
            candidates = body["candidates"]
            parts = candidates[0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts)
            finish_reason = candidates[0].get("finishReason")
        except (KeyError, IndexError, TypeError) as exc:
            # A safety block or truncation can produce candidates without parts.
            raise LLMResponseError(
                "LLM provider returned a malformed or empty response."
            ) from exc

        if not text.strip():
            raise LLMResponseError("LLM provider returned an empty response.")

        return LLMResponse(
            text=text,
            model=self.model,
            provider=self.name,
            usage=self._parse_usage(body.get("usageMetadata")),
            finish_reason=finish_reason,
        )

    @staticmethod
    def _parse_usage(meta: object) -> TokenUsage:
        if not isinstance(meta, dict):
            return TokenUsage()
        return TokenUsage(
            input_tokens=meta.get("promptTokenCount"),
            output_tokens=meta.get("candidatesTokenCount"),
            total_tokens=meta.get("totalTokenCount"),
        )

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield incremental text chunks from Gemini's streaming endpoint.

        Uses ``streamGenerateContent`` with ``alt=sse``. Provider errors before
        the first chunk raise a classified :class:`LLMError`; errors *during* the
        stream raise :class:`LLMTransientError` (the caller maps them to an SSE
        ``error`` event). The response stream is always closed on exit/cancel.
        """
        url = f"{self._base_url}/models/{self.model}:streamGenerateContent"
        params = {"alt": "sse"}

        yielded_any = False
        try:
            # Connect/read/write ceilings: the read timeout is the mid-stream idle
            # guard, so a stalled provider aborts instead of hanging forever.
            # Streaming needs a separate client with a longer read timeout so a
            # stalled provider aborts instead of using the default connect timeout.
            stream_timeout = httpx.Timeout(
                self._timeout,
                read=self._stream_idle_timeout,
            )
            async with (
                httpx.AsyncClient(timeout=stream_timeout, headers=self._headers) as stream_client,
                stream_client.stream(
                    "POST",
                    url,
                    params=params,
                    json=self._build_payload(messages),
                ) as response,
            ):
                # Status is only known after the connection opens; classify it
                # before reading any bytes so pre-stream failures are clean.
                if response.status_code != 200:
                    await response.aread()
                    raise self._classified_status_error(response.status_code)

                async for line in response.aiter_lines():
                    # Gemini SSE frames are ``data: {json}`` lines separated by
                    # blank lines; ignore non-data lines and parse each payload.
                    if not line.startswith("data:"):
                        continue
                    raw = line[len("data:") :].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    text = self._extract_stream_text(raw)
                    if text:
                        yielded_any = True
                        yield text
        except (LLMTransientError, LLMPermanentError, LLMResponseError):
            if yielded_any:
                # A failure after output began is mid-stream: the consumer already
                # received partial text, so treat it as transient (retryable state is
                # unrecoverable, but the API reports a clean error event).
                raise LLMTransientError("LLM stream failed mid-response.") from None
            raise
        except httpx.TimeoutException as exc:
            raise LLMTransientError(
                f"LLM stream timed out after {self._timeout}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMTransientError("LLM stream failed (network).") from exc

        if not yielded_any:
            raise LLMResponseError("LLM provider returned an empty stream.")

    @staticmethod
    def _classified_status_error(status_code: int) -> Exception:
        if status_code in _TRANSIENT_STATUS:
            return LLMTransientError(
                f"LLM provider unavailable (HTTP {status_code})."
            )
        if status_code in _PERMANENT_STATUS:
            return LLMPermanentError(
                f"LLM request rejected (HTTP {status_code})."
            )
        return LLMTransientError(f"Unexpected LLM response (HTTP {status_code}).")

    @staticmethod
    def _extract_stream_text(data: str) -> str:
        """Extract ``candidates[0].content.parts[*].text`` from one SSE frame.

        Malformed frames are skipped (a stray heartbeat can never crash the
        stream); a genuinely empty result surfaces as an ``LLMResponseError`` after
        the stream ends (see ``yielded_any``).
        """
        try:
            body = json.loads(data)
            parts = body["candidates"][0]["content"]["parts"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError):
            return ""
        return "".join(
            part.get("text", "") for part in parts if isinstance(part, dict)
        )
