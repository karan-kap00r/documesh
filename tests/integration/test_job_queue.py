"""Ingestion job queue tests: enqueue, claim, concurrency, retry, recovery.

Determinism: no ``sleep()``. Time-sensitive paths take explicit ``now`` or are
driven by directly manipulating ``available_at`` / ``lease_expires_at``.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from app.core.exceptions import PayloadTooLargeError, ValidationError
from app.db.models.document import Chunk, Document, DocumentVersion, IngestionJob
from app.db.repositories import IngestionJobRepository
from app.documents.enums import IngestionJobStatus, VersionStatus
from app.ingestion.jobs.schemas import IngestionPayload
from app.ingestion.jobs.service import (
    IngestionJobService,
    to_public,
)
from app.workers.ingestion import IngestionWorker
from tests.conftest import document_payload


def _payload(**overrides: object) -> IngestionPayload:
    return IngestionPayload.model_validate(document_payload(**overrides))


async def _enqueue(sf, **overrides: object) -> int:
    async with sf() as session:
        job, _created = await IngestionJobService(session).enqueue(_payload(**overrides))
        return job.id


async def _get(sf, job_id: int) -> IngestionJob:
    async with sf() as session:
        job = await session.get(IngestionJob, job_id)
        assert job is not None
        return job


async def _worker(sf, **kwargs: object) -> IngestionWorker:
    return IngestionWorker(
        sf,
        poll_interval=kwargs.get("poll_interval", 0.01),  # type: ignore[arg-type]
        processing_timeout=kwargs.get("processing_timeout", 60),  # type: ignore[arg-type]
        recovery_interval=kwargs.get("recovery_interval", 0.0),  # type: ignore[arg-type]
    )


async def _drain(sf, worker: IngestionWorker, max_jobs: int = 10) -> int:
    """Run claim+process until the queue is empty. Returns jobs processed."""
    processed = 0
    for _ in range(max_jobs):
        claimed = await worker._claim_one()
        if claimed is None:
            break
        await worker._process(claimed[0])
        processed += 1
    return processed


# --------------------------------------------------------------------- enqueue


async def test_enqueue_creates_durable_pending_job(test_session_factory) -> None:
    job_id = await _enqueue(test_session_factory)
    job = await _get(test_session_factory, job_id)

    assert job.status == IngestionJobStatus.PENDING
    assert job.attempt_count == 0
    assert job.max_attempts >= 1
    assert job.payload["slug"] == "docker-networking"
    assert job.payload["content"]
    assert job.available_at is not None


async def test_enqueue_does_not_touch_documents(test_session_factory) -> None:
    await _enqueue(test_session_factory)
    async with test_session_factory() as session:
        docs = (await session.execute(select(Document))).scalars().all()
        versions = (await session.execute(select(DocumentVersion))).scalars().all()
    assert docs == []
    assert versions == []


async def test_enqueue_rejects_oversized_content(test_session_factory) -> None:
    with pytest.raises(PayloadTooLargeError):
        await _enqueue(test_session_factory, content="x" * 600_000)
    async with test_session_factory() as session:
        jobs = (await session.execute(select(IngestionJob))).scalars().all()
    assert jobs == [], "a rejected request must not leave a job behind"


# ---------------------------------------------------------------------- claim


async def test_claim_moves_job_to_processing(test_session_factory) -> None:
    job_id = await _enqueue(test_session_factory)
    worker = await _worker(test_session_factory)

    claimed = await worker._claim_one()
    assert claimed is not None
    assert claimed[0] == job_id
    assert claimed[1] == 1  # first attempt

    job = await _get(test_session_factory, job_id)
    assert job.status == IngestionJobStatus.PROCESSING
    assert job.attempt_count == 1
    assert job.started_at is not None
    assert job.lease_expires_at is not None


async def test_claim_returns_none_when_empty(test_session_factory) -> None:
    worker = await _worker(test_session_factory)
    assert await worker._claim_one() is None


async def test_claim_skips_jobs_not_yet_available(test_session_factory) -> None:
    job_id = await _enqueue(test_session_factory)
    async with test_session_factory() as session:
        job = await session.get(IngestionJob, job_id)
        assert job is not None
        job.available_at = datetime.now(UTC) + timedelta(hours=1)
        await session.commit()

    worker = await _worker(test_session_factory)
    assert await worker._claim_one() is None


async def test_claim_orders_by_available_at_then_id(test_session_factory) -> None:
    first = await _enqueue(test_session_factory, slug="order-a")
    second = await _enqueue(test_session_factory, slug="order-b")
    worker = await _worker(test_session_factory)

    claimed = await worker._claim_one()
    assert claimed is not None and claimed[0] == first
    await worker._process(claimed[0])

    claimed2 = await worker._claim_one()
    assert claimed2 is not None and claimed2[0] == second


async def test_two_concurrent_workers_cannot_claim_same_job(
    test_session_factory,
) -> None:
    """The core race-condition test: FOR UPDATE SKIP LOCKED must serialize."""
    job_id = await _enqueue(test_session_factory)

    async def claim_once() -> int | None:
        # Each concurrent claimer uses its own session/transaction.
        worker = await _worker(test_session_factory)
        claimed = await worker._claim_one()
        return None if claimed is None else claimed[0]

    results = await asyncio.gather(*(claim_once() for _ in range(5)))

    winners = [r for r in results if r is not None]
    assert winners == [job_id], f"exactly one worker may claim, got {results}"

    job = await _get(test_session_factory, job_id)
    assert job.attempt_count == 1, "claiming must not double-increment attempts"


# ------------------------------------------------------------------ processing


async def test_successful_processing_end_to_end(test_session_factory) -> None:
    job_id = await _enqueue(test_session_factory)
    worker = await _worker(test_session_factory)

    processed = await _drain(test_session_factory, worker)
    assert processed == 1

    job = await _get(test_session_factory, job_id)
    assert job.status == IngestionJobStatus.COMPLETED
    assert job.document_id is not None
    assert job.document_version_id is not None
    assert job.completed_at is not None
    assert job.lease_expires_at is None
    assert job.error_code is None

    async with test_session_factory() as session:
        doc = await session.get(Document, job.document_id)
        version = await session.get(DocumentVersion, job.document_version_id)
        chunks = (
            await session.execute(
                select(Chunk).where(Chunk.document_version_id == job.document_version_id)
            )
        ).scalars().all()

    assert doc is not None and doc.slug == "docker-networking"
    assert version is not None and version.version_number == 1
    assert version.status == VersionStatus.ACTIVE
    assert len(chunks) >= 1
    assert all(c.content.strip() for c in chunks)


async def test_reprocessing_same_job_is_idempotent(test_session_factory) -> None:
    """A retried/crashed job must not create duplicate versions."""
    job_id = await _enqueue(test_session_factory)
    worker = await _worker(test_session_factory)
    await _drain(test_session_factory, worker)

    # Simulate an ambiguous completion: put the same job back to PENDING.
    async with test_session_factory() as session:
        job = await session.get(IngestionJob, job_id)
        assert job is not None
        job.status = IngestionJobStatus.PENDING
        job.available_at = datetime.now(UTC)
        job.lease_expires_at = None
        await session.commit()

    await _drain(test_session_factory, worker)

    async with test_session_factory() as session:
        versions = (await session.execute(select(DocumentVersion))).scalars().all()
        chunks = (await session.execute(select(Chunk))).scalars().all()

    assert len(versions) == 1, "identical content must not create a second version"
    assert len({c.chunk_index for c in chunks}) == len(chunks)


# --------------------------------------------------------------------- retries


async def test_transient_failure_schedules_retry(test_session_factory, monkeypatch) -> None:
    job_id = await _enqueue(test_session_factory)
    worker = await _worker(test_session_factory)
    claimed = await worker._claim_one()
    assert claimed is not None

    # Force a transient (unexpected) error inside the ingestion service.
    from app.ingestion import service as ingestion_service

    async def boom(self: object, **kwargs: object) -> None:
        raise RuntimeError("simulated infrastructure failure")

    monkeypatch.setattr(ingestion_service.IngestionService, "ingest", boom)

    await worker._process(claimed[0])

    job = await _get(test_session_factory, job_id)
    assert job.status == IngestionJobStatus.PENDING, "retryable → back to pending"
    assert job.attempt_count == 1
    assert job.available_at > datetime.now(UTC) - timedelta(seconds=1)
    assert job.error_code == "RuntimeError"
    assert job.lease_expires_at is None


async def test_permanent_failure_fails_immediately(test_session_factory, monkeypatch) -> None:
    job_id = await _enqueue(test_session_factory)
    worker = await _worker(test_session_factory)
    claimed = await worker._claim_one()
    assert claimed is not None

    from app.ingestion import service as ingestion_service

    async def reject(self: object, **kwargs: object) -> None:
        raise ValidationError("content is not ingestible")

    monkeypatch.setattr(ingestion_service.IngestionService, "ingest", reject)

    await worker._process(claimed[0])

    job = await _get(test_session_factory, job_id)
    assert job.status == IngestionJobStatus.FAILED
    assert job.failed_at is not None
    assert job.attempt_count == 1, "deterministic errors must not be retried"
    assert job.error_code == "ValidationError"


async def test_retries_exhausted_marks_failed(test_session_factory, monkeypatch) -> None:
    job_id = await _enqueue(test_session_factory)
    async with test_session_factory() as session:
        job = await session.get(IngestionJob, job_id)
        assert job is not None
        job.max_attempts = 2
        await session.commit()

    from app.ingestion import service as ingestion_service

    async def boom(self: object, **kwargs: object) -> None:
        raise RuntimeError("always fails")

    monkeypatch.setattr(ingestion_service.IngestionService, "ingest", boom)

    worker = await _worker(test_session_factory)

    # Attempt 1 → retry scheduled.
    claimed = await worker._claim_one()
    assert claimed is not None
    await worker._process(claimed[0])
    job = await _get(test_session_factory, job_id)
    assert job.status == IngestionJobStatus.PENDING
    assert job.attempt_count == 1

    # Make it immediately available again (backoff would otherwise delay it).
    async with test_session_factory() as session:
        job = await session.get(IngestionJob, job_id)
        assert job is not None
        job.available_at = datetime.now(UTC)
        await session.commit()

    # Attempt 2 → attempts exhausted → FAILED.
    claimed = await worker._claim_one()
    assert claimed is not None
    await worker._process(claimed[0])

    job = await _get(test_session_factory, job_id)
    assert job.status == IngestionJobStatus.FAILED
    assert job.attempt_count == 2
    assert job.failed_at is not None


async def test_worker_survives_a_failing_job_and_processes_next(
    test_session_factory, monkeypatch
) -> None:
    bad = await _enqueue(test_session_factory, slug="bad-job", content="   \n  ")
    good = await _enqueue(test_session_factory, slug="good-job")

    worker = await _worker(test_session_factory)
    processed = await _drain(test_session_factory, worker)

    assert processed == 2
    assert (await _get(test_session_factory, bad)).status == IngestionJobStatus.FAILED
    assert (await _get(test_session_factory, good)).status == IngestionJobStatus.COMPLETED


# --------------------------------------------------------------- stale recovery


async def test_stale_processing_job_is_requeued(test_session_factory) -> None:
    job_id = await _enqueue(test_session_factory)
    async with test_session_factory() as session:
        job = await session.get(IngestionJob, job_id)
        assert job is not None
        job.status = IngestionJobStatus.PROCESSING
        job.attempt_count = 1
        job.started_at = datetime.now(UTC) - timedelta(hours=2)
        job.lease_expires_at = datetime.now(UTC) - timedelta(hours=1)  # expired
        await session.commit()

    async with test_session_factory() as session:
        repo = IngestionJobRepository(session)
        recovered = await repo.recover_stale()
        await session.commit()

    assert recovered == [job_id]
    job = await _get(test_session_factory, job_id)
    assert job.status == IngestionJobStatus.PENDING
    assert job.lease_expires_at is None


async def test_stale_job_with_no_attempts_left_is_failed(test_session_factory) -> None:
    job_id = await _enqueue(test_session_factory)
    async with test_session_factory() as session:
        job = await session.get(IngestionJob, job_id)
        assert job is not None
        job.status = IngestionJobStatus.PROCESSING
        job.attempt_count = job.max_attempts
        job.lease_expires_at = datetime.now(UTC) - timedelta(minutes=1)
        await session.commit()

    async with test_session_factory() as session:
        repo = IngestionJobRepository(session)
        await repo.recover_stale()
        await session.commit()

    job = await _get(test_session_factory, job_id)
    assert job.status == IngestionJobStatus.FAILED
    assert job.error_code == "STALE_LEASE_EXPIRED"


async def test_live_lease_is_not_recovered(test_session_factory) -> None:
    job_id = await _enqueue(test_session_factory)
    worker = await _worker(test_session_factory)
    claimed = await worker._claim_one()
    assert claimed is not None

    async with test_session_factory() as session:
        repo = IngestionJobRepository(session)
        recovered = await repo.recover_stale()
        await session.commit()

    assert recovered == [], "a job with a live lease must not be stolen"
    assert (await _get(test_session_factory, job_id)).status == IngestionJobStatus.PROCESSING


# ------------------------------------------------------------------- utilities


async def test_public_view_hides_payload_and_internals(test_session_factory) -> None:
    job_id = await _enqueue(test_session_factory)
    job = await _get(test_session_factory, job_id)
    public = to_public(job)
    dumped = public.model_dump()

    assert "payload" not in dumped
    assert "last_error" not in dumped
    assert "lease_expires_at" not in dumped
    assert dumped["status"] == IngestionJobStatus.PENDING


# ------------------------------------------------------------------ idempotency


async def test_identical_submissions_create_one_job(test_session_factory) -> None:
    """The reported bug: two identical POSTs must not queue two jobs."""
    async with test_session_factory() as session:
        svc = IngestionJobService(session)
        first, created1 = await svc.enqueue(_payload())
    async with test_session_factory() as session:
        svc = IngestionJobService(session)
        second, created2 = await svc.enqueue(_payload())

    assert created1 is True
    assert created2 is False, "identical request must reuse the queued job"
    assert second.id == first.id

    async with test_session_factory() as session:
        jobs = (await session.execute(select(IngestionJob))).scalars().all()
    assert len(jobs) == 1, "exactly one job row for identical submissions"


async def test_cosmetic_differences_are_deduplicated(test_session_factory) -> None:
    """CRLF and trailing spaces must not create duplicate work."""
    async with test_session_factory() as session:
        first, _ = await IngestionJobService(session).enqueue(_payload())
    async with test_session_factory() as session:
        content = document_payload()["content"].replace("\n", "\r\n") + "   \n\n\n"
        second, created = await IngestionJobService(session).enqueue(
            _payload(content=content)
        )

    assert created is False
    assert second.id == first.id


async def test_changed_content_creates_a_new_job(test_session_factory) -> None:
    """Different content for the same slug is a real new version, not a dupe."""
    async with test_session_factory() as session:
        first, _ = await IngestionJobService(session).enqueue(_payload())
    async with test_session_factory() as session:
        second, created = await IngestionJobService(session).enqueue(
            _payload(content=document_payload()["content"] + "\n\nNew section.\n")
        )

    assert created is True
    assert second.id != first.id


async def test_same_content_different_slug_creates_new_job(
    test_session_factory,
) -> None:
    """Slug is document identity: same body under another slug is another doc."""
    async with test_session_factory() as session:
        first, _ = await IngestionJobService(session).enqueue(_payload())
    async with test_session_factory() as session:
        second, created = await IngestionJobService(session).enqueue(
            _payload(slug="docker-networking-copy")
        )

    assert created is True
    assert second.id != first.id


async def test_concurrent_identical_submissions_race_safely(
    test_session_factory,
) -> None:
    """Parallel identical requests: one row wins, the rest reuse it."""

    async def submit() -> tuple[int, bool]:
        async with test_session_factory() as session:
            job, created = await IngestionJobService(session).enqueue(_payload())
            return job.id, created

    results = await asyncio.gather(*(submit() for _ in range(5)))

    ids = {job_id for job_id, _ in results}
    assert len(ids) == 1, f"all submissions must collapse to one job, got {ids}"
    assert sum(1 for _, created in results if created) == 1, "exactly one creates"

    async with test_session_factory() as session:
        jobs = (await session.execute(select(IngestionJob))).scalars().all()
    assert len(jobs) == 1


async def test_deduplicated_after_completion_returns_completed_job(
    test_session_factory,
) -> None:
    """Re-submitting an already-processed document reports the finished job."""
    async with test_session_factory() as session:
        job, _ = await IngestionJobService(session).enqueue(_payload())
    worker = await _worker(test_session_factory)
    await _drain(test_session_factory, worker)

    async with test_session_factory() as session:
        again, created = await IngestionJobService(session).enqueue(_payload())

    assert created is False
    assert again.id == job.id
    assert again.status == IngestionJobStatus.COMPLETED
    # No duplicate document work was queued.
    async with test_session_factory() as session:
        versions = (await session.execute(select(DocumentVersion))).scalars().all()
    assert len(versions) == 1


async def test_archived_document_content_is_not_deduplicated(
    test_session_factory,
) -> None:
    """Archiving then re-submitting identical content must reactivate, not dedupe."""
    from app.documents.service import DocumentService

    async with test_session_factory() as session:
        job, _ = await IngestionJobService(session).enqueue(_payload())
    worker = await _worker(test_session_factory)
    await _drain(test_session_factory, worker)

    async with test_session_factory() as session:
        finished = await session.get(IngestionJob, job.id)
        assert finished is not None and finished.document_id is not None
        doc_id = finished.document_id
        await DocumentService(session).archive(doc_id)

    # Identical content again → dedup must be suppressed.
    async with test_session_factory() as session:
        again, created = await IngestionJobService(session).enqueue(_payload())

    assert created is True, "archived documents must not be deduplicated"
    assert again.id != job.id

    await _drain(test_session_factory, worker)

    async with test_session_factory() as session:
        from app.db.models.document import Document

        doc = await session.get(Document, doc_id)
    assert doc is not None and doc.status.value == "ACTIVE", "must be reactivated"
