"""SQLAlchemy models: documents, document_versions, chunks, ingestion_jobs.

Primary keys are BIGINT identity columns. Business identity (slug) is
independent of the primary key.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Computed,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import ENUM as PGEnum
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.config import get_settings
from app.db.base import Base
from app.documents.enums import (
    DocumentStatus,
    DocumentType,
    IngestionJobStatus,
    SourceType,
    VersionStatus,
)


def _embedding_dimension() -> int:
    """Dimension of the ``chunks.embedding`` column.

    Read from settings so the ORM and the migration agree. The physical column
    type is fixed by the migration; changing models requires a new migration
    and re-embedding every chunk (docs/STEP4_EMBEDDINGS_PLAN.md §6).
    """
    return get_settings().EMBEDDING_DIMENSION


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(
        BigInteger, Identity(), primary_key=True
    )
    external_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    slug: Mapped[str] = mapped_column(String(200), nullable=False, unique=True)
    source_type: Mapped[SourceType] = mapped_column(
        PGEnum(SourceType, name="source_type"), nullable=False
    )
    source_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    technology: Mapped[str] = mapped_column(String(100), nullable=False)
    document_type: Mapped[DocumentType] = mapped_column(
        PGEnum(DocumentType, name="document_type"), nullable=False
    )
    status: Mapped[DocumentStatus] = mapped_column(
        PGEnum(DocumentStatus, name="document_status"),
        nullable=False,
        default=DocumentStatus.ACTIVE,
    )
    doc_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), nullable=False,
        server_default=text("now()"),
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), nullable=False,
        server_default=text("now()"),
    )

    versions: Mapped[list[DocumentVersion]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        Index("ix_documents_technology", "technology"),
        Index("ix_documents_status", "status"),
    )


class DocumentVersion(Base):
    __tablename__ = "document_versions"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    raw_content: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_content: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[VersionStatus] = mapped_column(
        PGEnum(VersionStatus, name="version_status"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), nullable=False,
        server_default=text("now()"),
    )
    superseded_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True), nullable=True
    )

    document: Mapped[Document] = relationship(back_populates="versions")
    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="version", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        CheckConstraint("version_number >= 1", "ck_document_versions_number_positive"),
        Index(
            "uq_document_versions_document_version",
            "document_id",
            "version_number",
            unique=True,
        ),
        Index(
            "uq_document_versions_active_version",
            "document_id",
            unique=True,
            postgresql_where=text("status = 'ACTIVE'"),
        ),
    )


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    document_version_id: Mapped[int] = mapped_column(
        ForeignKey("document_versions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    size_units: Mapped[int] = mapped_column(Integer, nullable=False)
    size_unit: Mapped[str] = mapped_column(String(32), nullable=False)
    character_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    character_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    section_title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    heading_path: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )

    # Embeddings (Step 4). Nullable: chunks ingested before this step have no
    # vector, and placeholder vectors are forbidden — see
    # scripts/backfill_embeddings.py.
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(_embedding_dimension()), nullable=True
    )
    embedding_provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    embedded_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True), nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), nullable=False,
        server_default=text("now()"),
    )

    # Lexical search (Step 6). A *stored, generated* tsvector derived from
    # ``content``. PostgreSQL computes it on every INSERT/UPDATE, so it can never
    # drift from the text and the application never has to maintain it. The GIN
    # index (see migration 0007) makes ``@@`` / ``ts_rank_cd`` fast.
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', content)", persisted=True),
        nullable=False,
    )

    version: Mapped[DocumentVersion] = relationship(back_populates="chunks")

    __table_args__ = (
        CheckConstraint("chunk_index >= 0", "ck_chunks_index_nonnegative"),
        CheckConstraint("size_units > 0", "ck_chunks_size_positive"),
        Index("uq_chunks_version_index", "document_version_id", "chunk_index", unique=True),
        # Partial index for the backfill scan: rows still missing a vector.
        # Deliberately NOT an HNSW/IVFFlat ANN index — retrieval is not designed
        # yet; index selection belongs to the retrieval step.
        Index(
            "ix_chunks_missing_embedding",
            "id",
            postgresql_where=text("embedding IS NULL"),
        ),
        # GIN index backing lexical (full-text) retrieval of chunk content.
        Index("ix_chunks_search_vector", "search_vector", postgresql_using="gin"),
    )


class IngestionJob(Base):
    """Durable ingestion work item.

    The row carries the *complete* ingestion request in ``payload`` so a worker
    can process it long after the originating HTTP request has disappeared.
    ``status``/``available_at``/``lease_expires_at`` drive claiming, retry
    backoff and crash recovery.
    """

    __tablename__ = "ingestion_jobs"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    document_id: Mapped[int | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"), nullable=True
    )
    document_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("document_versions.id", ondelete="SET NULL"), nullable=True
    )
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    # sha256(slug + \0 + sha256(normalized_content)); collapses identical
    # submissions onto a single row. NULL only for legacy rows.
    idempotency_key: Mapped[str | None] = mapped_column(
        String(64), nullable=True
    )
    status: Mapped[IngestionJobStatus] = mapped_column(
        PGEnum(IngestionJobStatus, name="ingestion_job_status"),
        nullable=False,
        default=IngestionJobStatus.PENDING,
    )
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("5")
    )
    available_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), nullable=False, server_default=text("now()")
    )
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True), nullable=True
    )
    error_code: Mapped[str | None] = mapped_column(String(100), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), nullable=False,
        server_default=text("now()"),
    )
    updated_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True), nullable=True
    )
    started_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True), nullable=True
    )
    failed_at: Mapped[datetime | None] = mapped_column(
        sa.DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        CheckConstraint("attempt_count >= 0", "ck_ingestion_jobs_attempts_nonnegative"),
        CheckConstraint(
            "max_attempts >= 1", "ck_ingestion_jobs_max_attempts_positive"
        ),
        CheckConstraint(
            "attempt_count <= max_attempts", "ck_ingestion_jobs_attempt_within_max"
        ),
        Index("ix_ingestion_jobs_claim", "status", "available_at", "id"),
        Index("ix_ingestion_jobs_lease", "status", "lease_expires_at"),
        Index(
            "uq_ingestion_jobs_idempotency_key",
            "idempotency_key",
            unique=True,
            postgresql_where=text("idempotency_key IS NOT NULL"),
        ),
    )
