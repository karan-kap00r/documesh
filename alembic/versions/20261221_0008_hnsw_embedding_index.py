"""Add HNSW index on chunks.embedding for approximate nearest-neighbor search.

Without an ANN index every semantic search performs a sequential scan over all
chunk embeddings. HNSW (Hierarchical Navigable Small Worlds) gives sub-linear
query time with high recall, and is the index type pgvector recommends for
cosine-distance queries.

The index is created with ``CONCURRENTLY`` inside a raw ``execute()`` outside of
a transaction so it does not lock the table for writes during construction. This
is safe for online deployments: reads and writes continue while the index builds.

Parameters:
  m = 16              — connections per layer (pgvector default; good balance)
  ef_construction = 200 — build-time search width (higher = slower build, better recall)

The ``vector_cosine_ops`` operator class matches the ``<=>`` cosine distance
operator used by ``Chunk.embedding.cosine_distance()`` in the repository.

The index covers only rows where ``embedding IS NOT NULL`` (a partial index),
so pre-Step-4 rows without vectors do not inflate the graph.

Revision ID: 0008_hnsw_embedding_index
Revises: 0007_chunk_lexical_search
Create Date: 2026-12-21
"""
from __future__ import annotations

from alembic import op

revision: str = "0008_hnsw_embedding_index"
down_revision: str = "0007_chunk_lexical_search"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # Must run outside a transaction block for CONCURRENTLY.
    op.execute("COMMIT")
    op.execute(
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_chunks_embedding_hnsw "
        "ON chunks USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 200) "
        "WHERE embedding IS NOT NULL"
    )


def downgrade() -> None:
    # Must run outside a transaction block for CONCURRENTLY.
    op.execute("COMMIT")
    op.execute("DROP INDEX CONCURRENTLY IF EXISTS ix_chunks_embedding_hnsw")
