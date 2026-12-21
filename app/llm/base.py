"""LLM provider abstraction (Step 9).

Everything downstream — the LLM service, RAG orchestration — depends on this
module only, never on a provider SDK. Adding a provider means implementing the
protocol and registering it in ``factory.py``.

Retry policy: **providers do not retry.** The application-level ``LLMService``
owns a single bounded retry for transient failures, so retry loops cannot compound
(provider × service × caller).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from app.core.exceptions import DocuMeshError

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class Message:
    """One chat message in the provider-neutral sequence."""

    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Normalized usage info, when the provider exposes it.

    Kept optional and provider-neutral so application logic never depends on
    provider-specific usage fields.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized completion returned by every provider."""

    text: str
    model: str
    provider: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str | None = None


class LLMError(DocuMeshError):
    """Base class for LLM generation failures.

    The *public* ``message`` is always the class default (a safe, generic string);
    a detail string passed at raise-time is kept only for server-side logging and
    is never serialized to clients. Providers may attach specifics without risking
    a leak of upstream/SDK error text into API responses.
    """

    code = "LLM_ERROR"
    message = "Answer generation failed."
    status_code = 502

    def __init__(self, detail: str | None = None) -> None:
        # NOTE: do NOT call super().__init__(detail) — that would set ``message``
        # to the detail and leak it to the client via the error handler.
        self.detail = detail
        DocuMeshError.__init__(self)  # keep the class-level safe ``message``


class LLMTransientError(LLMError):
    """Retryable: timeout, rate limit, provider 5xx, temporary network failure."""

    code = "LLM_TRANSIENT"
    message = "The answer generation service is temporarily unavailable."


class LLMPermanentError(LLMError):
    """Not retryable: bad credentials, unsupported model, malformed request."""

    code = "LLM_PERMANENT"
    message = "The answer generation request was rejected."


class LLMResponseError(LLMError):
    """Provider returned something we cannot trust (empty/malformed output)."""

    code = "LLM_INVALID_RESPONSE"
    message = "The answer generation service returned an invalid response."


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal generation contract.

    ``name`` and ``model`` identify the provider/model for logging and the
    response payload.
    """

    name: str
    model: str

    async def generate(self, messages: list[Message]) -> LLMResponse:
        """Return a normalized completion for ``messages``.

        Implementations must raise :class:`LLMTransientError` or
        :class:`LLMPermanentError` rather than leaking provider-specific
        exceptions, must enforce their own timeout, and must not retry internally.
        """
        ...

    def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield the completion as incremental text chunks, in order.

        The full concatenation of the yielded chunks is the answer. Implementations
        must enforce their own timeout, close the underlying connection when the
        consumer stops iterating (client disconnect / cancellation), and map
        failures to :class:`LLMTransientError` / :class:`LLMPermanentError`.
        Providers must not raise provider-specific exceptions through the stream.

        Note: this is a plain method returning an async iterator, so implementations
        are ``def`` + ``async def ... yield`` (from Protocol, a non-async method that
        returns an async generator).
        """
        ...

    async def close(self) -> None:
        """Release any resources held by the provider (e.g. HTTP connections)."""
        ...
