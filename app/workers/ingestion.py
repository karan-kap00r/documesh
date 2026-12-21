"""Ingestion worker: a long-running process, independent of the API.

Run with::

    python -m app.workers.ingestion

Loop shape
----------
1. Recover stale jobs (periodically, not every iteration).
2. Claim exactly one available job in a *short* transaction
   (``FOR UPDATE SKIP LOCKED``), committing before processing starts.
3. Process it via :class:`IngestionJobService` (Step 2 ingestion logic).
4. Repeat; sleep ``INGESTION_WORKER_POLL_INTERVAL_SECONDS`` when idle.

Concurrency: several worker containers may run at once. Claiming is protected
by ``FOR UPDATE SKIP LOCKED``, so a job is processed by exactly one worker.
Processing is sequential within a worker — correctness over throughput.

Crash recovery: a claimed job holds a lease
(``lease_expires_at = now + INGESTION_JOB_PROCESSING_TIMEOUT_SECONDS``). If a
worker dies mid-job, another worker requeues it once the lease expires.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import time

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.repositories import IngestionJobRepository
from app.db.session import create_engine, create_session_factory
from app.embeddings.factory import create_embedding_provider
from app.embeddings.service import EmbeddingService
from app.ingestion.jobs.service import IngestionJobService

logger = structlog.get_logger(__name__)


class IngestionWorker:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        poll_interval: float,
        processing_timeout: int,
        recovery_interval: float,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.poll_interval = poll_interval
        self.processing_timeout = processing_timeout
        self.recovery_interval = recovery_interval
        # Built once at startup by main(); injected into every job so we never
        # construct provider HTTP clients per job.
        self.embedder = embedder
        self._stopping = asyncio.Event()
        self._last_recovery = 0.0

    # ------------------------------------------------------------------ signal
    def request_stop(self) -> None:
        if not self._stopping.is_set():
            logger.info("worker_stopping")
            self._stopping.set()

    def _install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError):  # pragma: no cover
                loop.add_signal_handler(sig, self.request_stop)

    # -------------------------------------------------------------------- loop
    async def run(self) -> None:
        self._install_signal_handlers()
        logger.info(
            "worker_started",
            poll_interval_seconds=self.poll_interval,
            processing_timeout_seconds=self.processing_timeout,
            recovery_interval_seconds=self.recovery_interval,
        )
        try:
            while not self._stopping.is_set():
                await self._maybe_recover()

                claimed = await self._claim_one()
                if claimed is None:
                    await self._sleep(self.poll_interval)
                    continue

                job_id, attempt = claimed
                await self._process(job_id)
                logger.debug("worker_iteration_done", job_id=job_id, attempt=attempt)
        finally:
            logger.info("worker_stopped")

    async def _sleep(self, seconds: float) -> None:
        """Sleep, but wake immediately on shutdown."""
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stopping.wait(), timeout=seconds)

    # ---------------------------------------------------------------- recovery
    async def _maybe_recover(self) -> None:
        now = time.monotonic()
        if now - self._last_recovery < self.recovery_interval:
            return
        self._last_recovery = now

        async with self.session_factory() as session:
            repo = IngestionJobRepository(session)
            recovered = await repo.recover_stale()
            await session.commit()

        if recovered:
            logger.info("stale_job_recovered", job_ids=recovered, count=len(recovered))

    # ------------------------------------------------------------------- claim
    async def _claim_one(self) -> tuple[int, int] | None:
        """Claim a job in its own short transaction. Returns (job_id, attempt)."""
        async with self.session_factory() as session:
            repo = IngestionJobRepository(session)
            job = await repo.claim_next(lease_seconds=self.processing_timeout)
            if job is None:
                await session.rollback()
                return None
            job_id, attempt = job.id, job.attempt_count
            # Commit the claim before doing any real work: the row lock must not
            # be held across document processing.
            await session.commit()

        logger.info(
            "job_claimed",
            job_id=job_id,
            attempt_count=attempt,
            processing_timeout_seconds=self.processing_timeout,
        )
        return job_id, attempt

    # --------------------------------------------------------------- processing
    async def _process(self, job_id: int) -> None:
        async with self.session_factory() as session:
            service = IngestionJobService(
                session,
                session_factory=self.session_factory,
                embedder=self.embedder,
            )
            job = await service.get(job_id)
            if job is None:  # pragma: no cover - claimed rows cannot vanish
                logger.error("job_vanished_after_claim", job_id=job_id)
                return
            try:
                await service.process_claimed(job)
            except Exception:  # noqa: BLE001 - one bad job must not kill the worker
                # process_claimed already records the failure; this guard exists
                # so a bug in failure handling cannot crash the whole loop.
                logger.exception("job_processing_crashed", job_id=job_id)


async def main() -> None:
    configure_logging()
    settings = get_settings()

    engine = create_engine()
    session_factory = create_session_factory(engine)

    # Fail fast with an actionable message if migrations have not been applied,
    # rather than crash-looping on every poll.
    from sqlalchemy import text
    from sqlalchemy.exc import ProgrammingError

    try:
        async with session_factory() as session:
            await session.execute(text("SELECT 1 FROM ingestion_jobs LIMIT 1"))
    except ProgrammingError as exc:
        await engine.dispose()
        logger.error(
            "worker_schema_missing",
            hint="run: docker compose exec api alembic upgrade head",
        )
        raise SystemExit(
            "ingestion_jobs table is missing — apply migrations before starting "
            "the worker (docker compose exec api alembic upgrade head)."
        ) from exc

    worker = IngestionWorker(
        session_factory,
        poll_interval=settings.INGESTION_WORKER_POLL_INTERVAL_SECONDS,
        processing_timeout=settings.INGESTION_JOB_PROCESSING_TIMEOUT_SECONDS,
        recovery_interval=settings.INGESTION_WORKER_RECOVERY_INTERVAL_SECONDS,
        embedder=EmbeddingService(
            create_embedding_provider(settings),
            batch_size=settings.EMBEDDING_BATCH_SIZE,
        ),
    )
    await _warn_on_model_drift(engine, settings)
    try:
        await worker.run()
    finally:
        await engine.dispose()
        logger.info("worker_resources_released")


async def _warn_on_model_drift(engine: object, settings: object) -> None:
    """Surface a model change before it silently mixes vector spaces.

    Cheap check: list the distinct ``embedding_model`` values currently stored.
    If any differ from the configured model, existing vectors were produced by
    a different model and must be re-embedded before retrieval is meaningful.
    """
    from sqlalchemy import text

    from app.db.models.document import Chunk

    async with engine.connect() as conn:  # type: ignore[attr-defined]
        rows = await conn.execute(
            text(
                "SELECT DISTINCT embedding_model FROM chunks "
                "WHERE embedding_model IS NOT NULL"
            )
        )
        stored = {row[0] for row in rows}

    configured = settings.EMBEDDING_MODEL  # type: ignore[attr-defined]
    mismatched = stored - {configured}
    del Chunk  # imported for ORM metadata registration only
    if mismatched:
        logger.warning(
            "embedding_model_drift_detected",
            configured_model=configured,
            stored_models=sorted(mismatched),
            action="re-embed all chunks before relying on similarity search",
        )


if __name__ == "__main__":
    asyncio.run(main())
