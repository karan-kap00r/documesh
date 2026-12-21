"""chunk lexical search: stored tsvector + GIN index (Step 6)

Adds full-text-search support to ``chunks`` for hybrid retrieval:

* ``search_vector tsvector`` — a **stored, generated** column:
  ``to_tsvector('english', content)``. PostgreSQL recomputes it on every
  INSERT/UPDATE, so it can never drift from ``content`` and the application
  never maintains it.
* ``ix_chunks_search_vector`` — GIN index on ``search_vector`` so
  ``search_vector @@ websearch_to_tsquery(...)`` and ``ts_rank_cd`` are fast.

Design notes
------------
* **Generated, not trigger-based.** A ``GENERATED ALWAYS AS (...) STORED``
  column keeps the invariant in the schema itself; there is no rebuild path to
  forget and no application code path that can write a stale vector.
* **Backfills existing rows automatically.** Adding a stored generated column
  computes the value for every existing row as part of the ``ALTER TABLE``.
* **No unaccent/stemming extension dependencies** beyond PostgreSQL's built-in
  ``english`` configuration, which is present in every standard image.
* Deliberately scoped to this one column/index — no other index changes, and the
  Step 5 pgvector ANN decision is untouched.

Revision ID: 0007_chunk_lexical_search
Revises: 0006_chunk_embeddings
Create Date: 2026-12-03

"""
from __future__ import annotations

from alembic import op

revision: str = "0007_chunk_lexical_search"
down_revision: str = "0006_chunk_embeddings"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    # Stored generated column: PostgreSQL fills it for all existing rows.
    op.execute(
        "ALTER TABLE chunks ADD COLUMN search_vector tsvector "
        "GENERATED ALWAYS AS (to_tsvector('english', content)) STORED"
    )
    op.execute(
        "CREATE INDEX ix_chunks_search_vector ON chunks USING gin (search_vector)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_chunks_search_vector")
    op.execute("ALTER TABLE chunks DROP COLUMN IF EXISTS search_vector")
