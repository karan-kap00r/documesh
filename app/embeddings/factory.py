"""Provider factory: settings → EmbeddingProvider.

Deliberately a single function, not a plugin framework. Unknown providers are
rejected explicitly — there is no silent fallback to another model.
"""

from __future__ import annotations

import structlog

from app.core.config import Settings
from app.embeddings.base import EmbeddingProvider
from app.embeddings.fake import DeterministicFakeProvider
from app.embeddings.openai import OpenAIEmbeddingProvider

logger = structlog.get_logger(__name__)


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    provider = settings.EMBEDDING_PROVIDER

    if provider == "fake":
        logger.info(
            "embedding_provider_selected",
            provider="fake",
            model=settings.EMBEDDING_MODEL,
            dimension=settings.EMBEDDING_DIMENSION,
            note="deterministic fake vectors; not semantically meaningful",
        )
        return DeterministicFakeProvider(
            model=settings.EMBEDDING_MODEL,
            dimension=settings.EMBEDDING_DIMENSION,
        )

    if provider == "openai":
        logger.info(
            "embedding_provider_selected",
            provider="openai",
            model=settings.EMBEDDING_MODEL,
            dimension=settings.EMBEDDING_DIMENSION,
            base_url=settings.EMBEDDING_BASE_URL,
        )
        return OpenAIEmbeddingProvider(
            api_key=settings.EMBEDDING_API_KEY,
            model=settings.EMBEDDING_MODEL,
            dimension=settings.EMBEDDING_DIMENSION,
            timeout_seconds=settings.EMBEDDING_TIMEOUT_SECONDS,
            base_url=settings.EMBEDDING_BASE_URL,
        )

    # Unreachable through pydantic Literal validation, kept as a hard stop if
    # the settings type is ever widened.
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {provider!r}")
