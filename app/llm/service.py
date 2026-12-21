"""LLM service (Step 9): provider-independent generation with validation.

The service is the only application-level entry to generation. It:

* converts a ``PromptPayload`` into provider-neutral ``Message``s,
* invokes the configured :class:`LLMProvider` (obtained from the factory),
* **validates** the response (present, non-empty, bounded),
* performs **at most** ``LLM_MAX_RETRIES`` retries for transient failures,
* maps failures to application-level errors (never leaks SDK/provider objects).

It does **no** retrieval and **no** context construction — those belong to the RAG
service. Keeping this layer narrow is what allows swapping Gemini for Groq,
OpenAI, etc. without touching retrieval.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import structlog

from app.core.config import get_settings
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


@dataclass(frozen=True, slots=True)
class GeneratedAnswer:
    """Normalized generation result for the API layer."""

    text: str
    provider: str
    model: str
    usage: TokenUsage
    latency_ms: float
    #: True when the answer came from the deterministic insufficient-context path.
    insufficient_context: bool = False


class LLMService:
    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    async def generate(self, messages: list[Message]) -> GeneratedAnswer:
        """Generate a grounded answer from provider-neutral messages.

        A provider-originated failure is classified: transient failures are retried
        up to ``LLM_MAX_RETRIES`` times (bounded), then surfaced as a sanitized
        application error; permanent failures and invalid responses surface
        immediately. There is no silent provider fallback.

        Accepts ``Message``s (not a prompt payload) so this layer stays independent
        of the prompt/context modules — no import cycle, clean separation.
        """
        settings = get_settings()
        if not messages:
            raise LLMResponseError("No messages supplied to the LLM.")
        started = time.perf_counter()

        max_retries = settings.LLM_MAX_RETRIES
        attempt = 0
        while True:
            attempt += 1
            try:
                response = await self.provider.generate(messages)
                text = self._validate_response(response)
                latency = round((time.perf_counter() - started) * 1000, 2)
                logger.info(
                    "llm_generation_completed",
                    llm_provider=self.provider.name,
                    llm_model=self.provider.model,
                    attempt=attempt,
                    generation_latency_ms=latency,
                    output_length=len(text),
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                )
                return GeneratedAnswer(
                    text=text,
                    provider=response.provider,
                    model=response.model,
                    usage=response.usage,
                    latency_ms=latency,
                )
            except LLMTransientError as exc:
                logger.warning(
                    "llm_transient_failure",
                    llm_provider=self.provider.name,
                    llm_model=self.provider.model,
                    attempt=attempt,
                    error_code=type(exc).__name__,
                )
                if attempt > max_retries:
                    # Re-raise as-is: the provider-safe application error, already
                    # sanitized by the provider (no SQL/stack/SDK leakage).
                    raise
                # bounded retry; loop continues
            except (LLMPermanentError, LLMResponseError):
                # Deterministic failures: no retry, surface immediately.
                logger.error(
                    "llm_permanent_or_invalid_failure",
                    llm_provider=self.provider.name,
                    llm_model=self.provider.model,
                    attempt=attempt,
                )
                raise

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Stream a grounded answer as incremental text chunks.

        Retry policy differs from :meth:`generate` because a stream cannot be
        replayed safely once bytes have been emitted:

        * A **transient** failure *before the first chunk* is retried up to
          ``LLM_MAX_RETRIES`` times (bounded), then re-raised sanitized.
        * A **transient** failure *after* the first chunk is surfaced immediately
          (retrying would duplicate already-delivered text).
        * Permanent / invalid-response failures surface immediately.

        The caller (SSE endpoint) owns framing; this layer only yields text and
        raises sanitized :class:`LLMError` subclasses.
        """
        settings = get_settings()
        if not messages:
            raise LLMResponseError("No messages supplied to the LLM.")

        max_retries = settings.LLM_MAX_RETRIES
        attempt = 0
        while True:
            attempt += 1
            started = time.perf_counter()
            emitted = 0
            try:
                async for chunk in self.provider.stream(messages):
                    if not isinstance(chunk, str):
                        raise LLMResponseError(
                            "LLM provider streamed a non-string chunk."
                        )
                    if not chunk:
                        continue
                    emitted += len(chunk)
                    yield chunk
                logger.info(
                    "llm_stream_completed",
                    llm_provider=self.provider.name,
                    llm_model=self.provider.model,
                    attempt=attempt,
                    stream_latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    output_length=emitted,
                )
                return
            except LLMTransientError as exc:
                logger.warning(
                    "llm_stream_transient_failure",
                    llm_provider=self.provider.name,
                    llm_model=self.provider.model,
                    attempt=attempt,
                    emitted=emitted,
                    error_code=type(exc).__name__,
                )
                # Only retry if nothing has been delivered yet. Mid-stream retries
                # would duplicate output; surface the sanitized error instead.
                if emitted > 0 or attempt > max_retries:
                    raise
            except (LLMPermanentError, LLMResponseError):
                logger.error(
                    "llm_stream_permanent_or_invalid_failure",
                    llm_provider=self.provider.name,
                    llm_model=self.provider.model,
                    attempt=attempt,
                )
                raise

    @staticmethod
    def _validate_response(response: object) -> str:
        """Reject anything the API should never expose. Returns the clean text."""
        if not isinstance(response, LLMResponse):
            raise LLMResponseError("LLM provider returned an unexpected type.")
        if not isinstance(response.text, str):
            raise LLMResponseError("LLM response text is not a string.")
        text = response.text.strip()
        if not text:
            raise LLMResponseError("LLM provider returned an empty response.")
        return text
