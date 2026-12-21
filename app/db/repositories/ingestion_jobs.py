"""IngestionJob repository: durable queue operations.

Transaction policy
------------------
Nothing here commits. The caller decides the transaction boundary:

* ``enqueue``               → called inside the request transaction.
* ``claim_next``            → own short transaction (SELECT ... FOR UPDATE SKIP
                              LOCKED + status flip), committed by the worker
                              *before* any document processing starts.
* ``mark_completed``/``fail`` → own short transaction after processing.

No row lock is ever held across document processing.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.document import IngestionJob
from app.documents.enums import IngestionJobStatus


def _now() -> datetime:
    return datetime.now(UTC)


class IngestionJobRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # ------------------------------------------------------------------ create
    async def enqueue(
        self,
        *,
        payload: dict[str, Any],
        max_attempts: int,
        idempotency_key: str | None = None,
        document_id: int | None = None,
    ) -> tuple[IngestionJob, bool]:
        """Persist a PENDING job, or return the existing one for this key.

        Returns ``(job, created)``. When an identical request has already been
        queued, the existing row is returned with ``created=False`` — no second
        job, no second unit of work.

        Uniqueness is enforced by ``uq_ingestion_jobs_idempotency_key``, so two
        concurrent identical requests race safely: the loser hits the index and
        re-reads the winner's row (SAVEPOINT keeps the outer transaction alive).
        """
        if idempotency_key is not None:
            existing = await self.get_by_idempotency_key(idempotency_key)
            if existing is not None:
                return existing, False

        job = IngestionJob(
            payload=payload,
            idempotency_key=idempotency_key,
            status=IngestionJobStatus.PENDING,
            attempt_count=0,
            max_attempts=max_attempts,
            available_at=_now(),
            document_id=document_id,
            created_at=_now(),
            updated_at=_now(),
        )

        savepoint = await self.session.begin_nested()
        try:
            self.session.add(job)
            await self.session.flush()
            await savepoint.commit()
            return job, True
        except IntegrityError:
            await savepoint.rollback()
            if idempotency_key is None:  # pragma: no cover - nothing else can conflict
                raise
            raced = await self.get_by_idempotency_key(idempotency_key)
            if raced is None:  # pragma: no cover - constraint failed for another reason
                raise
            return raced, False

    async def get_by_idempotency_key(self, key: str) -> IngestionJob | None:
        stmt = select(IngestionJob).where(IngestionJob.idempotency_key == key)
        return (await self.session.execute(stmt)).scalar_one_or_none()

    # ------------------------------------------------------------------- read
    async def get(self, job_id: int) -> IngestionJob | None:
        return await self.session.get(IngestionJob, job_id)

    # ------------------------------------------------------------------ claim
    async def claim_next(self, *, lease_seconds: int) -> IngestionJob | None:
        """Atomically claim the oldest available PENDING job.

        ``FOR UPDATE SKIP LOCKED`` makes concurrent workers skip rows another
        transaction has already locked, so two workers can never claim the same
        job. The caller commits immediately after this returns.
        """
        stmt = (
            select(IngestionJob)
            .where(
                IngestionJob.status == IngestionJobStatus.PENDING,
                IngestionJob.available_at <= _now(),
            )
            .order_by(IngestionJob.available_at, IngestionJob.id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        job = (await self.session.execute(stmt)).scalar_one_or_none()
        if job is None:
            return None

        now = _now()
        job.status = IngestionJobStatus.PROCESSING
        job.attempt_count = job.attempt_count + 1
        job.started_at = now
        job.updated_at = now
        job.lease_expires_at = now + timedelta(seconds=lease_seconds)
        await self.session.flush()
        return job

    # ------------------------------------------------------- state transitions
    async def mark_completed(
        self,
        job: IngestionJob,
        *,
        document_id: int | None,
        document_version_id: int | None,
    ) -> IngestionJob:
        now = _now()
        job.status = IngestionJobStatus.COMPLETED
        job.document_id = document_id
        job.document_version_id = document_version_id
        job.completed_at = now
        job.updated_at = now
        job.lease_expires_at = None
        job.error_code = None
        job.last_error = None
        await self.session.flush()
        return job

    async def schedule_retry(
        self, job: IngestionJob, *, delay_seconds: int, error_code: str, error: str
    ) -> IngestionJob:
        now = _now()
        job.status = IngestionJobStatus.PENDING
        job.available_at = now + timedelta(seconds=delay_seconds)
        job.updated_at = now
        job.lease_expires_at = None
        job.error_code = error_code
        job.last_error = error[:2000]
        await self.session.flush()
        return job

    async def mark_failed(
        self, job: IngestionJob, *, error_code: str, error: str
    ) -> IngestionJob:
        now = _now()
        job.status = IngestionJobStatus.FAILED
        job.failed_at = now
        job.updated_at = now
        job.lease_expires_at = None
        job.error_code = error_code
        job.last_error = error[:2000]
        await self.session.flush()
        return job

    # --------------------------------------------------------- stale recovery
    async def recover_stale(self, *, now: datetime | None = None) -> list[int]:
        """Return jobs whose worker died mid-processing to the PENDING queue.

        A job is stale when it is PROCESSING and its lease has expired. Jobs
        that already exhausted their attempts are failed instead of retried.
        Returns the ids of the jobs that were touched.

        Uses ``UPDATE ... WHERE lease_expires_at < now()`` in a single statement
        so it is race-free against a worker that is merely slow (which renews
        its lease and thereby pushes ``lease_expires_at`` forward).
        """
        current = now or _now()

        # Attempts exhausted → terminal failure.
        exhausted_stmt = (
            update(IngestionJob)
            .where(
                IngestionJob.status == IngestionJobStatus.PROCESSING,
                IngestionJob.lease_expires_at.is_not(None),
                IngestionJob.lease_expires_at < current,
                IngestionJob.attempt_count >= IngestionJob.max_attempts,
            )
            .values(
                status=IngestionJobStatus.FAILED,
                failed_at=current,
                updated_at=current,
                lease_expires_at=None,
                error_code="STALE_LEASE_EXPIRED",
                last_error=(
                    "Worker lease expired while processing and no attempts remain."
                ),
            )
            .returning(IngestionJob.id)
        )
        failed_ids = list((await self.session.execute(exhausted_stmt)).scalars().all())

        # Attempts remain → back to PENDING, immediately claimable.
        retry_stmt = (
            update(IngestionJob)
            .where(
                IngestionJob.status == IngestionJobStatus.PROCESSING,
                IngestionJob.lease_expires_at.is_not(None),
                IngestionJob.lease_expires_at < current,
                IngestionJob.attempt_count < IngestionJob.max_attempts,
            )
            .values(
                status=IngestionJobStatus.PENDING,
                available_at=current,
                updated_at=current,
                lease_expires_at=None,
                error_code="STALE_LEASE_EXPIRED",
                last_error="Worker lease expired while processing; requeued.",
            )
            .returning(IngestionJob.id)
        )
        retry_ids = list((await self.session.execute(retry_stmt)).scalars().all())

        return failed_ids + retry_ids

    async def renew_lease(self, job_id: int, *, lease_seconds: int) -> None:
        """Heartbeat: push the lease out so stale recovery ignores this job."""
        now = _now()
        await self.session.execute(
            update(IngestionJob)
            .where(
                IngestionJob.id == job_id,
                IngestionJob.status == IngestionJobStatus.PROCESSING,
            )
            .values(
                lease_expires_at=now + timedelta(seconds=lease_seconds),
                updated_at=now,
            )
        )
        await self.session.flush()

    # -------------------------------------------------------------- utilities
    async def has_available(self) -> bool:
        """True when any PENDING job is claimable right now."""
        stmt = (
            select(IngestionJob.id)
            .where(
                IngestionJob.status == IngestionJobStatus.PENDING,
                IngestionJob.available_at <= _now(),
            )
            .limit(1)
        )
        return (await self.session.execute(stmt)).first() is not None
