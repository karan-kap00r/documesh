"""chunk embeddings (pgvector)

Adds semantic embeddings to ``chunks``:

* ``embedding vector(EMBEDDING_DIMENSION)`` — real pgvector column, nullable
* ``embedding_provider``, ``embedding_model`` — provenance for the vector space
* ``embedded_at`` — when the vector was produced
* partial index ``ix_chunks_missing_embedding`` for the backfill scan

Design notes
------------
* **Nullable on purpose.** Chunks ingested in Steps 2/3 have no embedding.
  The spec forbids placeholder vectors to satisfy NOT NULL, so existing rows
  stay NULL until ``scripts/backfill_embeddings.py`` processes them.
* **Dimension comes from settings.** The physical column type is fixed here;
  changing the model later needs a new migration plus re-embedding every chunk.
  ``embedding_model`` on each row makes such a migration auditable.
* **No ANN index (HNSW/IVFFlat).** Retrieval is not designed yet; index choice
  (recall vs latency vs build cost) belongs to the retrieval step.

Revision ID: 0006_chunk_embeddings
Revises: 0005_job_idempotency
Create Date: 2026-12-02

"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from app.core.config import get_settings

revision: str = "0006_chunk_embeddings"
down_revision: str = "0005_job_idempotency"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    dimension = get_settings().EMBEDDING_DIMENSION

    # The extension migration (0001) already created it; re-asserting is cheap
    # and keeps this migration runnable on a partially provisioned database.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.execute(
        f"ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding vector({dimension})"
    )
    op.add_column(
        "chunks", sa.Column("embedding_provider", sa.String(length=64), nullable=True)
    )
    op.add_column(
        "chunks", sa.Column("embedding_model", sa.String(length=128), nullable=True)
    )
    op.add_column(
        "chunks",
        sa.Column("embedded_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_index(
        "ix_chunks_missing_embedding",
        "chunks",
        ["id"],
        postgresql_where=sa.text("embedding IS NULL"),
    )


def downgrade() -> None:
    op.drop_index("ix_chunks_missing_embedding", table_name="chunks")
    op.drop_column("chunks", "embedded_at")
    op.drop_column("chunks", "embedding_model")
    op.drop_column("chunks", "embedding_provider")
    op.drop_column("chunks", "embedding")
