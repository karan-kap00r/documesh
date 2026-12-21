"""Deterministic fake LLM provider.

Used by:
* automated tests (no network, no credentials, reproducible output)
* local development (``LLM_PROVIDER=fake``, the default)

The "answer" is a deterministic, grounded-style summary built from the **user
message** it receives — it echoes which source labels were present and does not
invent facts. That makes the full RAG flow observable end-to-end without a model,
while never requiring a key.

Tests can also program this provider to return specific text or raise specific
errors via ``scripted_response`` / ``raise_error``.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator

from app.llm.base import (
    LLMPermanentError,
    LLMProvider,
    LLMResponse,
    LLMTransientError,
    Message,
    TokenUsage,
)

_SOURCE_LABEL_RE = re.compile(r"<<<(S\d+)_START>>>")


class FakeLLMProvider(LLMProvider):
    def __init__(self, *, model: str = "fake-llm") -> None:
        self.name = "fake"
        self.model = model
        self.call_count = 0
        #: When set, ``generate`` returns this text instead of the derived answer.
        self.scripted_response: str | None = None
        #: When set, ``generate`` raises this instead of returning.
        self.raise_error: Exception | None = None
        #: When set, ``stream`` raises this *mid-stream* (after the first chunk).
        self.stream_error: Exception | None = None
        #: Word-chunk delays for streaming (0 = no delay; tests use small sleeps).
        self.stream_delay: float = 0.0
        #: Last messages seen (for assertions).
        self.last_messages: list[Message] | None = None

    async def generate(self, messages: list[Message]) -> LLMResponse:
        self.call_count += 1
        self.last_messages = list(messages)

        if self.raise_error is not None:
            raise self.raise_error

        if self.scripted_response is not None:
            text = self.scripted_response
        else:
            text = self._derive_answer(messages)

        return LLMResponse(
            text=text,
            model=self.model,
            provider=self.name,
            usage=TokenUsage(
                input_tokens=sum(len(m.content.split()) for m in messages),
                output_tokens=len(text.split()),
                total_tokens=sum(len(m.content.split()) for m in messages)
                + len(text.split()),
            ),
            finish_reason="stop",
        )

    def _derive_answer(self, messages: list[Message]) -> str:
        """Deterministic, grounded summary referencing the source labels present."""
        user = next((m.content for m in messages if m.role == "user"), "")
        labels = list(dict.fromkeys(_SOURCE_LABEL_RE.findall(user)))
        if not labels:
            return "I don't have enough information in the indexed documents to answer this."
        cited = ", ".join(f"[{label}]" for label in labels)
        return f"Based on the provided context {cited}, here is a grounded answer."

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Yield the deterministic answer word-by-word.

        ``raise_error`` is honoured before any chunk (a pre-stream failure);
        ``stream_error`` is raised after the first chunk (a mid-stream failure),
        so both paths can be tested.
        """
        self.call_count += 1
        self.last_messages = list(messages)

        if self.raise_error is not None:
            raise self.raise_error

        text = self.scripted_response or self._derive_answer(messages)
        chunks = text.split(" ")
        for index, word in enumerate(chunks):
            if index == 1 and self.stream_error is not None:
                raise self.stream_error
            if self.stream_delay:
                await asyncio.sleep(self.stream_delay)
            yield word + (" " if index < len(chunks) - 1 else "")

    async def close(self) -> None:
        pass


__all__ = [
    "FakeLLMProvider",
    "LLMPermanentError",
    "LLMTransientError",
]
