"""Document domain enums, stored as PostgreSQL native enums."""

from __future__ import annotations

from enum import StrEnum


class SourceType(StrEnum):
    MANUAL = "MANUAL"
    FILE = "FILE"


class DocumentType(StrEnum):
    DOCUMENTATION = "DOCUMENTATION"
    REFERENCE = "REFERENCE"
    GUIDE = "GUIDE"
    TUTORIAL = "TUTORIAL"
    RFC = "RFC"
    ADR = "ADR"
    RUNBOOK = "RUNBOOK"
    CHANGELOG = "CHANGELOG"


class DocumentStatus(StrEnum):
    ACTIVE = "ACTIVE"
    ARCHIVED = "ARCHIVED"


class VersionStatus(StrEnum):
    ACTIVE = "ACTIVE"
    SUPERSEDED = "SUPERSEDED"


class ContentFormat(StrEnum):
    TEXT = "text"
    MARKDOWN = "markdown"


class IngestionJobStatus(StrEnum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
