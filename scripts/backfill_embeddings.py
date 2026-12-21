"""Backfill embeddings for chunks that have none.

Not part of the job system: this is an explicit operational script, run once
after deploying Step 4 against a database populated by Steps 2/3.

    docker compose exec api python scripts/backfill_embeddings.py --limit 500

Behaviour
---------
* Selects chunks with ``embedding IS NULL``, ordered by id, in batches.
* Skips nothing implicitly: a chunk with a NULL embedding is always a
  candidate. Rows already embedded (non-NULL) are never touched.
* Idempotent: re-running continues where it left off.
* Each batch is embedded **outside** any transaction, then written in its own
  short transaction.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import UTC, datetime  # noqa: E402

import structlog  # noqa: E402
from sqlalchemy import select  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.db.models.document import Chunk  # noqa: E402
from app.db.session import create_engine, create_session_factory  # noqa: E402
from app.embeddings.factory import create_embedding_provider  # noqa: E402
from app.embeddings.service import EmbeddingService  # noqa: E402

logger = structlog.get_logger(__name__)

DEFAULT_BATCH = 100


async def backfill(*, limit_per_run: int | None, batch_size: int) -> int:
    settings = get_settings()
    embedder = EmbeddingService(
        create_embedding_provider(settings),
        batch_size=settings.EMBEDDING_BATCH_SIZE,
    )

    engine = create_engine()
    factory = create_session_factory(engine)
    total = 0

    try:
        while True:
            # Read candidates in a short transaction.
            async with factory() as session:
                stmt = (
                    select(Chunk.id, Chunk.content)
                    .where(Chunk.embedding.is_(None))
                    .order_by(Chunk.id)
                    .limit(batch_size)
                )
                rows = (await session.execute(stmt)).all()

            if not rows:
                break

            ids = [row.id for row in rows]
            texts = [row.content for row in rows]

            # Network call happens with NO transaction open.
            vectors = await embedder.embed_texts(texts)

            # Persist the batch atomically.
            async with factory() as session:
                now = datetime.now(UTC)
                for chunk_id, vector in zip(ids, vectors, strict=True):
                    chunk = await session.get(Chunk, chunk_id)
                    if chunk is None:  # deleted while we worked
                        continue
                    chunk.embedding = vector
                    chunk.embedding_provider = embedder.provider_name
                    chunk.embedding_model = embedder.model
                    chunk.embedded_at = now
                await session.commit()

            total += len(rows)
            logger.info(
                "backfill_batch_persisted",
                batch_size=len(rows),
                total_embedded=total,
            )

            if limit_per_run is not None and total >= limit_per_run:
                logger.info("backfill_limit_reached", limit=limit_per_run, total=total)
                break
    finally:
        await engine.dispose()

    logger.info("backfill_completed", total_embedded=total)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill chunk embeddings.")
    parser.add_argument(
        "--limit", type=int, default=None, help="stop after N chunks (default: all)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH, help="rows per batch"
    )
    args = parser.parse_args()

    asyncio.run(backfill(limit_per_run=args.limit, batch_size=args.batch_size))


if __name__ == "__main__":
    main()
