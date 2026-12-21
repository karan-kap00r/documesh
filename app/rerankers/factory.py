"""Reranker factory: settings → Reranker.

Deliberately a single function, not a plugin framework. Unknown providers are
rejected explicitly — there is no silent fallback to another model.
"""

from __future__ import annotations

import structlog

from app.core.config import Settings
from app.rerankers.base import Reranker
from app.rerankers.cohere import CohereReranker
from app.rerankers.fake import DeterministicFakeReranker

logger = structlog.get_logger(__name__)


def create_reranker(settings: Settings) -> Reranker:
    provider = settings.RERANK_PROVIDER

    if provider == "fake":
        logger.info(
            "reranker_selected",
            provider="fake",
            model=settings.RERANK_MODEL,
            note="deterministic lexical-overlap reranker; not a real cross-encoder",
        )
        return DeterministicFakeReranker(model=settings.RERANK_MODEL)

    if provider == "cohere":
        logger.info(
            "reranker_selected",
            provider="cohere",
            model=settings.RERANK_MODEL,
            base_url=settings.RERANK_BASE_URL,
        )
        return CohereReranker(
            api_key=settings.RERANK_API_KEY,
            model=settings.RERANK_MODEL,
            timeout_seconds=settings.RERANK_TIMEOUT_SECONDS,
            base_url=settings.RERANK_BASE_URL,
        )

    # Unreachable through pydantic Literal validation, kept as a hard stop if
    # the settings type is ever widened.
    raise ValueError(f"Unknown RERANK_PROVIDER: {provider!r}")
