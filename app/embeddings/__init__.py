"""Embedding package: provider abstraction, implementations and service."""

from app.embeddings.base import (
    EmbeddingError,
    EmbeddingPermanentError,
    EmbeddingProvider,
    EmbeddingResponseError,
    EmbeddingTransientError,
)
from app.embeddings.factory import create_embedding_provider
from app.embeddings.service import EmbeddingService
from app.embeddings.validator import validate_embeddings

__all__ = [
    "EmbeddingError",
    "EmbeddingPermanentError",
    "EmbeddingProvider",
    "EmbeddingResponseError",
    "EmbeddingService",
    "EmbeddingTransientError",
    "create_embedding_provider",
    "validate_embeddings",
]
