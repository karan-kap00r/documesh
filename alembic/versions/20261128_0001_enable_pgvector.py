"""enable pgvector extension

Revision ID: 0001_enable_pgvector
Revises:
Create Date: 2026-11-28

"""
from __future__ import annotations

from alembic import op

revision: str = "0001_enable_pgvector"
down_revision: str | None = None
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade() -> None:
    op.execute("DROP EXTENSION IF EXISTS vector")
