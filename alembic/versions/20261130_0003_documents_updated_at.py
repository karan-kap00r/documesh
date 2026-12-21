"""enforce documents.updated_at on write

Adds a trigger so ``documents.updated_at`` always advances when the row
changes, regardless of which code path (or raw SQL) performed the update.
``updated_at`` is never set explicitly by the trigger's caller — the trigger
overwrites whatever was assigned.

Revision ID: 0003_documents_updated_at
Revises: 0002_document_domain
Create Date: 2026-11-30

"""
from __future__ import annotations

from alembic import op

revision: str = "0003_documents_updated_at"
down_revision: str = "0002_document_domain"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE OR REPLACE FUNCTION documesh_touch_updated_at()
        RETURNS trigger AS $$
        BEGIN
            NEW.updated_at := now();
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )
    op.execute(
        """
        CREATE TRIGGER trg_documents_touch_updated_at
        BEFORE UPDATE ON documents
        FOR EACH ROW
        EXECUTE FUNCTION documesh_touch_updated_at();
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_documents_touch_updated_at ON documents;")
    op.execute("DROP FUNCTION IF EXISTS documesh_touch_updated_at();")
