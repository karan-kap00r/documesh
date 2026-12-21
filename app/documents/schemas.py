"""Pydantic schemas for document ingestion and read models."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.documents.enums import (
    ContentFormat,
    DocumentStatus,
    DocumentType,
    SourceType,
)

SLUG_MAX_LENGTH = 200
TITLE_MAX_LENGTH = 500
TECHNOLOGY_MAX_LENGTH = 100
SLUG_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
SOURCE_URI_MAX_LENGTH = 2048


class DocumentCreateRequest(BaseModel):
    model_config = {"str_strip_whitespace": True}

    title: str = Field(min_length=1, max_length=TITLE_MAX_LENGTH)
    slug: str = Field(min_length=1, max_length=SLUG_MAX_LENGTH)
    technology: str = Field(min_length=1, max_length=TECHNOLOGY_MAX_LENGTH)
    document_type: DocumentType = DocumentType.DOCUMENTATION
    source_type: SourceType = SourceType.MANUAL
    source_uri: str | None = Field(default=None, max_length=SOURCE_URI_MAX_LENGTH)
    content_format: ContentFormat
    content: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("title")
    @classmethod
    def title_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("title must not be blank")
        return v

    @field_validator("slug")
    @classmethod
    def slug_valid(cls, v: str) -> str:
        slug = v.strip().lower()
        if not slug or not SLUG_PATTERN.match(slug):
            raise ValueError(
                "slug must be lowercase alphanumeric words separated by hyphens "
                "(e.g. 'python-asyncio-tasks')"
            )
        return slug

    @field_validator("technology")
    @classmethod
    def technology_normalized(cls, v: str) -> str:
        tech = v.strip().lower()
        if not tech:
            raise ValueError("technology must not be blank")
        return tech

    @field_validator("source_uri")
    @classmethod
    def source_uri_valid(cls, v: str | None) -> str | None:
        if v is None:
            return None
        uri = v.strip()
        if uri and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://\S+$|^[\w./-]+$", uri):
            raise ValueError("source_uri must be a URL or a relative path")
        return uri or None

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("content must not be empty or whitespace-only")
        return v


class VersionSummary(BaseModel):
    id: int
    version_number: int
    content_hash: str
    chunk_count: int | None = None
    status: VersionStatusLiteral
    created_at: datetime


class DocumentIngestionResponse(BaseModel):
    id: int
    title: str
    slug: str
    technology: str
    status: DocumentStatus
    created: bool
    duplicate: bool
    current_version: VersionSummary | None = None


class DocumentListItem(BaseModel):
    id: int
    title: str
    slug: str
    technology: str
    document_type: DocumentType
    status: DocumentStatus
    created_at: datetime
    updated_at: datetime


class DocumentDetail(BaseModel):
    id: int
    title: str
    slug: str
    technology: str
    document_type: DocumentType
    source_type: SourceType
    source_uri: str | None
    status: DocumentStatus
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    version_count: int
    active_version: VersionSummary | None = None


class DocumentVersionItem(BaseModel):
    id: int
    version_number: int
    status: str
    content_hash: str
    created_at: datetime
    superseded_at: datetime | None = None


class ChunkItem(BaseModel):
    id: int
    chunk_index: int
    section_title: str | None
    heading_path: list[str] | None
    content: str
    size_units: int
    size_unit: str
    character_start: int | None
    character_end: int | None


class DocumentListResponse(BaseModel):
    items: list[DocumentListItem]
    total: int
    limit: int
    offset: int


class ChunkListResponse(BaseModel):
    items: list[ChunkItem]
    total: int
    limit: int
    offset: int


VersionStatusLiteral = Literal["ACTIVE", "SUPERSEDED"]
