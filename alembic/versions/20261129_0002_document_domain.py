"""document domain: documents, document_versions, chunks, ingestion_jobs

Revision ID: 0002_document_domain
Revises: 0001_enable_pgvector
Create Date: 2026-11-29

"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0002_document_domain"
down_revision: str = "0001_enable_pgvector"
branch_labels: str | None = None
depends_on: str | None = None


source_type = pg.ENUM(
    "MANUAL", "FILE", name="source_type", schema="public", create_type=False
)
document_type = pg.ENUM(
    "DOCUMENTATION",
    "REFERENCE",
    "GUIDE",
    "TUTORIAL",
    "RFC",
    "ADR",
    "RUNBOOK",
    "CHANGELOG",
    name="document_type",
    schema="public",
    create_type=False,
)
document_status = pg.ENUM(
    "ACTIVE", "ARCHIVED", name="document_status", schema="public", create_type=False
)
version_status = pg.ENUM(
    "ACTIVE", "SUPERSEDED", name="version_status", schema="public", create_type=False
)
job_status = pg.ENUM(
    "PENDING", "PROCESSING", "COMPLETED", "FAILED",
    name="ingestion_job_status",
    schema="public",
    create_type=False,
)


def upgrade() -> None:
    """Create enums, then tables.

    Enums are created with explicit IF-NOT-EXISTS DO blocks, and the table
    columns reference the pre-existing types by name (create_type=False) so
    op.create_table never emits its own CREATE TYPE for an existing type.
    """
    bind = op.get_bind()
    enum_specs = {
        "source_type": "'MANUAL', 'FILE'",
        "document_type": (
            "'DOCUMENTATION', 'REFERENCE', 'GUIDE', 'TUTORIAL', "
            "'RFC', 'ADR', 'RUNBOOK', 'CHANGELOG'"
        ),
        "document_status": "'ACTIVE', 'ARCHIVED'",
        "version_status": "'ACTIVE', 'SUPERSEDED'",
        "ingestion_job_status": "'PENDING', 'PROCESSING', 'COMPLETED', 'FAILED'",
    }
    for name, values in enum_specs.items():
        bind.execute(sa.text(
            "DO $$ BEGIN "
            "IF NOT EXISTS (SELECT 1 FROM pg_type t JOIN pg_namespace n "
            "ON t.typnamespace = n.oid WHERE t.typname = '" + name + "' "
            "AND n.nspname = 'public') THEN "
            "CREATE TYPE public." + name + " AS ENUM (" + values + "); "
            "END IF; END $$;"
        ))

    op.create_table(
        "documents",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("external_id", sa.String(255), nullable=True),
        sa.Column("title", sa.String(500), nullable=False),
        sa.Column("slug", sa.String(200), nullable=False),
        sa.Column("source_type", source_type, nullable=False),
        sa.Column("source_uri", sa.Text(), nullable=True),
        sa.Column("technology", sa.String(100), nullable=False),
        sa.Column("document_type", document_type, nullable=False),
        sa.Column("status", document_status, nullable=False),
        sa.Column("metadata", pg.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.UniqueConstraint("slug", name="uq_documents_slug"),
            )
    op.create_index("ix_documents_technology", "documents", ["technology"])
    op.create_index("ix_documents_status", "documents", ["status"])

    op.create_table(
        "document_versions",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column(
            "document_id",
            sa.BigInteger(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("raw_content", sa.Text(), nullable=False),
        sa.Column("normalized_content", sa.Text(), nullable=False),
        sa.Column("status", version_status, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("superseded_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("version_number >= 1", name="ck_document_versions_number_positive"),
            )
    op.create_index(
        "uq_document_versions_document_version",
        "document_versions",
        ["document_id", "version_number"],
        unique=True,
            )
    op.create_index(
        "uq_document_versions_active_version",
        "document_versions",
        ["document_id"],
        unique=True,
        postgresql_where=sa.text("status = 'ACTIVE'"),
            )
    op.create_index("ix_document_versions_document_id", "document_versions", ["document_id"])
    op.create_index("ix_document_versions_content_hash", "document_versions", ["content_hash"])

    op.create_table(
        "chunks",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column(
            "document_version_id",
            sa.BigInteger(),
            sa.ForeignKey("document_versions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("size_units", sa.Integer(), nullable=False),
        sa.Column("size_unit", sa.String(32), nullable=False),
        sa.Column("character_start", sa.Integer(), nullable=True),
        sa.Column("character_end", sa.Integer(), nullable=True),
        sa.Column("section_title", sa.String(500), nullable=True),
        sa.Column("heading_path", pg.JSONB(), nullable=True),
        sa.Column("metadata", pg.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.CheckConstraint("chunk_index >= 0", name="ck_chunks_index_nonnegative"),
        sa.CheckConstraint("size_units > 0", name="ck_chunks_size_positive"),
            )
    op.create_index(
        "uq_chunks_version_index",
        "chunks",
        ["document_version_id", "chunk_index"],
        unique=True,
            )
    op.create_index("ix_chunks_document_version_id", "chunks", ["document_version_id"])

    op.create_table(
        "ingestion_jobs",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column(
            "document_id",
            sa.BigInteger(),
            sa.ForeignKey("documents.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "document_version_id",
            sa.BigInteger(),
            sa.ForeignKey("document_versions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("status", job_status, nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("error_code", sa.String(100), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("attempt_count >= 0", name="ck_ingestion_jobs_attempts_nonnegative"),
            )
    op.create_index("ix_ingestion_jobs_status", "ingestion_jobs", ["status"])


def downgrade() -> None:
    op.drop_index("ix_ingestion_jobs_status", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")
    op.drop_index("ix_chunks_document_version_id", table_name="chunks")
    op.drop_index("uq_chunks_version_index", table_name="chunks")
    op.drop_table("chunks")
    op.drop_index("ix_document_versions_content_hash", table_name="document_versions")
    op.drop_index("ix_document_versions_document_id", table_name="document_versions")
    op.drop_index("uq_document_versions_active_version", table_name="document_versions")
    op.drop_index("uq_document_versions_document_version", table_name="document_versions")
    op.drop_table("document_versions")
    op.drop_index("ix_documents_status", table_name="documents")
    op.drop_index("ix_documents_technology", table_name="documents")
    op.drop_table("documents")
    for enum in (job_status, version_status, document_status, document_type, source_type):
        enum.drop(op.get_bind(), checkfirst=True)
