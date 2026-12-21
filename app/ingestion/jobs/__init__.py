"""Ingestion job package (queue schemas and application service)."""

from app.ingestion.jobs.schemas import (
    IngestionAcceptedResponse,
    IngestionJobResponse,
    IngestionPayload,
    JobError,
)
from app.ingestion.jobs.service import (
    FailureKind,
    IngestionJobService,
    classify_error,
    to_public,
)

__all__ = [
    "FailureKind",
    "IngestionAcceptedResponse",
    "IngestionJobResponse",
    "IngestionJobService",
    "IngestionPayload",
    "JobError",
    "classify_error",
    "to_public",
]
