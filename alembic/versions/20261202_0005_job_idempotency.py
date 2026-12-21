"""ingestion job idempotency key

Adds ``idempotency_key`` to ``ingestion_jobs`` with a UNIQUE constraint so two
identical submissions (same slug + same normalized content) collapse onto one
row instead of queuing duplicate work.

Uniqueness is enforced by the database, not by a check-then-insert in the
application: concurrent identical requests race on the index and the loser is
resolved by reading back the winner's row.

The column is nullable only for pre-existing rows created before this
migration (there are none in a clean install). New rows always set it.

Revision ID: 0005_job_idempotency
Revises: 0004_job_queue
Create Date: 2026-12-02

"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0005_job_idempotency"
down_revision: str = "0004_job_queue"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.add_column(
        "ingestion_jobs",
        sa.Column("idempotency_key", sa.String(length=64), nullable=True),
    )
    op.create_index(
        "uq_ingestion_jobs_idempotency_key",
        "ingestion_jobs",
        ["idempotency_key"],
        unique=True,
        # NULL keys (legacy rows) are exempt from uniqueness.
        postgresql_where=sa.text("idempotency_key IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_ingestion_jobs_idempotency_key", table_name="ingestion_jobs"
    )
    op.drop_column("ingestion_jobs", "idempotency_key")
