"""LLM provider factory: settings → LLMProvider.

A single function, not a plugin framework. Unknown providers are rejected
explicitly — there is no silent fallback to another model.
"""

from __future__ import annotations

import structlog

from app.core.config import Settings
from app.llm.base import LLMProvider
from app.llm.fake import FakeLLMProvider
from app.llm.gemini import GeminiLLMProvider

logger = structlog.get_logger(__name__)


def create_llm_provider(settings: Settings) -> LLMProvider:
    provider = settings.LLM_PROVIDER

    if provider == "fake":
        logger.info(
            "llm_provider_selected",
            provider="fake",
            model=settings.LLM_MODEL,
            note="deterministic fake generation; no network, no key",
        )
        return FakeLLMProvider(model=settings.LLM_MODEL)

    if provider == "gemini":
        logger.info(
            "llm_provider_selected",
            provider="gemini",
            model=settings.LLM_MODEL,
            max_output_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
            temperature=settings.LLM_TEMPERATURE,
        )
        return GeminiLLMProvider(
            api_key=settings.LLM_API_KEY,
            model=settings.LLM_MODEL,
            timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
            max_output_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
            temperature=settings.LLM_TEMPERATURE,
            stream_idle_timeout_seconds=settings.LLM_STREAM_IDLE_TIMEOUT_SECONDS,
        )

    # Unreachable through pydantic Literal validation, kept as a hard stop if the
    # settings type is ever widened.
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}")
