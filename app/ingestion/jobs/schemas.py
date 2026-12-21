"""Ingestion job schemas.

The *payload* stored on the job is the validated ingestion request. It is
written once at enqueue time and never mutated, so the worker can rebuild a
complete, self-contained unit of work from the row alone.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.documents.enums import (
    ContentFormat,
    DocumentType,
    IngestionJobStatus,
    SourceType,
)


class IngestionPayload(BaseModel):
    """Everything the worker needs to ingest, with no request-scoped state."""

    title: str = Field(min_length=1, max_length=500)
    slug: str = Field(min_length=1, max_length=200)
    technology: str = Field(min_length=1, max_length=100)
    document_type: DocumentType = DocumentType.DOCUMENTATION
    source_type: SourceType = SourceType.MANUAL
    source_uri: str | None = Field(default=None, max_length=2048)
    content_format: ContentFormat
    content: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("title", "slug", "technology")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class JobError(BaseModel):
    """Sanitized error view. Never contains stack traces or SQL."""

    code: str
    message: str


class IngestionJobResponse(BaseModel):
    """Public view of a job.

    Deliberately excludes ``payload`` (document content), internal columns and
    raw exception text.
    """

    id: int
    status: IngestionJobStatus
    attempt_count: int
    max_attempts: int
    document_id: int | None = None
    document_version_id: int | None = None
    created_at: datetime
    available_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    failed_at: datetime | None = None
    error: JobError | None = None


class IngestionAcceptedResponse(BaseModel):
    """202 response: the job is durable, processing has not happened yet."""

    job_id: int
    status: IngestionJobStatus
    status_url: str
    poll_interval_seconds: int
    #: ``False`` when an identical submission was already queued and this
    #: response refers to that existing job (idempotent retry).
    created: bool = True
