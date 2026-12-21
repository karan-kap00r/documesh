"""ingestion job queue: payload, retry and lease fields

Evolves ``ingestion_jobs`` from a per-call audit record into a durable work
queue that a separate worker process can claim after the HTTP request that
created it has long gone.

Changes
-------
* ``payload`` (JSONB, NOT NULL)      — the complete ingestion request, so the
  worker never depends on request-scoped memory.
* ``max_attempts`` (INT, default 5)  — bounded retries.
* ``available_at`` (TIMESTAMPTZ)     — earliest time this job may be claimed;
  drives both retry backoff and normal polling.
* ``lease_expires_at`` (TIMESTAMPTZ) — set when a worker claims the job. A job
  stuck in ``PROCESSING`` past this timestamp is presumed orphaned by a crashed
  worker and becomes recoverable.
* ``failed_at`` replaces ``finished_at`` semantics; ``completed_at`` is added
  alongside it (renamed from ``finished_at``).
* ``last_error`` (TEXT) replaces ``error_message``.

Index
-----
``ix_ingestion_jobs_claim`` on ``(status, available_at, id)`` backs the claim
query ``WHERE status='PENDING' AND available_at <= now() ORDER BY id``.

Revision ID: 0004_job_queue
Revises: 0003_documents_updated_at
Create Date: 2026-12-02

"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0004_job_queue"
down_revision: str = "0003_documents_updated_at"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # --- rename legacy columns -------------------------------------------
    op.alter_column("ingestion_jobs", "finished_at", new_column_name="completed_at")
    op.alter_column("ingestion_jobs", "error_message", new_column_name="last_error")

    # --- new queue columns -----------------------------------------------
    op.add_column(
        "ingestion_jobs",
        sa.Column(
            "payload",
            pg.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.add_column(
        "ingestion_jobs",
        sa.Column(
            "max_attempts", sa.Integer(), nullable=False, server_default=sa.text("5")
        ),
    )
    op.add_column(
        "ingestion_jobs",
        sa.Column(
            "available_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.add_column(
        "ingestion_jobs",
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "ingestion_jobs",
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "ingestion_jobs",
        sa.Column("failed_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_check_constraint(
        "ck_ingestion_jobs_max_attempts_positive",
        "ingestion_jobs",
        "max_attempts >= 1",
    )
    op.create_check_constraint(
        "ck_ingestion_jobs_attempt_within_max",
        "ingestion_jobs",
        "attempt_count <= max_attempts",
    )

    # --- claim index ------------------------------------------------------
    op.create_index(
        "ix_ingestion_jobs_claim",
        "ingestion_jobs",
        ["status", "available_at", "id"],
    )
    # Stale-recovery query scans PROCESSING rows by lease expiry.
    op.create_index(
        "ix_ingestion_jobs_lease",
        "ingestion_jobs",
        ["status", "lease_expires_at"],
    )
    # The old single-column status index is subsumed by ix_ingestion_jobs_claim.
    op.drop_index("ix_ingestion_jobs_status", table_name="ingestion_jobs")


def downgrade() -> None:
    op.create_index("ix_ingestion_jobs_status", "ingestion_jobs", ["status"])
    op.drop_index("ix_ingestion_jobs_lease", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_claim", table_name="ingestion_jobs")

    op.drop_constraint(
        "ck_ingestion_jobs_attempt_within_max", "ingestion_jobs", type_="check"
    )
    op.drop_constraint(
        "ck_ingestion_jobs_max_attempts_positive", "ingestion_jobs", type_="check"
    )

    op.drop_column("ingestion_jobs", "failed_at")
    op.drop_column("ingestion_jobs", "updated_at")
    op.drop_column("ingestion_jobs", "lease_expires_at")
    op.drop_column("ingestion_jobs", "available_at")
    op.drop_column("ingestion_jobs", "max_attempts")
    op.drop_column("ingestion_jobs", "payload")

    op.alter_column("ingestion_jobs", "last_error", new_column_name="error_message")
    op.alter_column("ingestion_jobs", "completed_at", new_column_name="finished_at")
