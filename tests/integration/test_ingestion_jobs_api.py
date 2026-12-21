"""API tests for the ingestion job status endpoint and 202 enqueue contract."""

from __future__ import annotations

import pytest

from tests.conftest import document_payload

pytestmark = pytest.mark.asyncio


async def test_post_returns_202_with_job_id(api) -> None:
    resp = await api.post("/api/v1/documents", document_payload())
    assert resp.status_code == 202
    body = resp.json()
    assert body["job_id"] > 0
    assert body["status"] == "PENDING"
    assert body["status_url"] == f"/api/v1/ingestion-jobs/{body['job_id']}"


async def test_job_status_pending_then_completed(api) -> None:
    from app.db.session import create_engine, create_session_factory
    from app.workers.ingestion import IngestionWorker

    resp = await api.post("/api/v1/documents", document_payload(slug="job-api-doc"))
    job_id = resp.json()["job_id"]

    # The enqueue response itself reports PENDING (durable job accepted). Polling
    # for PENDING here would race a live worker container that may claim the job
    # immediately, so assert the contract on the response, then drive locally.
    assert resp.json()["status"] == "PENDING"

    engine = create_engine()
    try:
        worker = IngestionWorker(
            create_session_factory(engine),
            poll_interval=0.01,
            processing_timeout=60,
            recovery_interval=0.0,
        )
        while True:
            claimed = await worker._claim_one()
            if claimed is None:
                break
            await worker._process(claimed[0])
    finally:
        await engine.dispose()

    done = (await api.get(f"/api/v1/ingestion-jobs/{job_id}")).json()
    assert done["status"] == "COMPLETED"
    assert done["attempt_count"] == 1
    assert done["document_id"] is not None
    assert done["document_version_id"] is not None
    assert done["completed_at"] is not None
    assert done["error"] is None


async def test_job_status_processing(api) -> None:
    from app.db.session import create_engine, create_session_factory
    from app.workers.ingestion import IngestionWorker

    resp = await api.post("/api/v1/documents", document_payload(slug="job-processing"))
    job_id = resp.json()["job_id"]

    engine = create_engine()
    try:
        worker = IngestionWorker(
            create_session_factory(engine),
            poll_interval=0.01,
            processing_timeout=60,
            recovery_interval=0.0,
        )
        claimed = await worker._claim_one()
        assert claimed is not None
    finally:
        await engine.dispose()

    body = (await api.get(f"/api/v1/ingestion-jobs/{job_id}")).json()
    assert body["status"] == "PROCESSING"
    assert body["started_at"] is not None
    assert body["completed_at"] is None


async def test_job_status_failed_is_sanitized(api, monkeypatch) -> None:
    """A failed job exposes a sanitized code+message, never a traceback or DSN."""
    from datetime import UTC, datetime

    from sqlalchemy import update

    from app.db.models.document import IngestionJob
    from app.db.session import create_engine, create_session_factory
    from app.ingestion import service as ingestion_service
    from app.workers.ingestion import IngestionWorker

    resp = await api.post("/api/v1/documents", document_payload(slug="job-fails"))
    job_id = resp.json()["job_id"]

    async def boom(self: object, **kwargs: object) -> None:
        raise RuntimeError("connect failed: postgresql://user:secret@db:5432/x")

    monkeypatch.setattr(ingestion_service.IngestionService, "ingest", boom)

    engine = create_engine()
    factory = create_session_factory(engine)
    try:
        worker = IngestionWorker(
            factory,
            poll_interval=0.01,
            processing_timeout=60,
            recovery_interval=0.0,
        )
        while True:
            claimed = await worker._claim_one()
            if claimed is None:
                break
            await worker._process(claimed[0])
            # Skip the retry backoff so the loop drains within the test.
            async with factory() as s:
                await s.execute(
                    update(IngestionJob)
                    .where(IngestionJob.id == job_id)
                    .values(available_at=datetime.now(UTC))
                )
                await s.commit()
    finally:
        await engine.dispose()

    body = (await api.get(f"/api/v1/ingestion-jobs/{job_id}")).json()
    assert body["status"] == "FAILED"
    assert body["error"] is not None
    assert body["error"]["code"] == "RuntimeError"
    # Neither the driver DSN nor a traceback may reach the client.
    assert "postgresql://" not in body["error"]["message"]
    assert "Traceback" not in str(body)


async def test_job_not_found(api) -> None:
    resp = await api.get("/api/v1/ingestion-jobs/99999999")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "NOT_FOUND"


async def test_job_invalid_id(api) -> None:
    assert (await api.get("/api/v1/ingestion-jobs/abc")).status_code == 422
    assert (await api.get("/api/v1/ingestion-jobs/0")).status_code == 422
    assert (await api.get("/api/v1/ingestion-jobs/-1")).status_code == 422


async def test_invalid_request_creates_no_job(api) -> None:
    from sqlalchemy import func, select

    from app.db.models.document import IngestionJob
    from app.db.session import create_engine, create_session_factory

    resp = await api.post("/api/v1/documents", document_payload(slug="Bad Slug!"))
    assert resp.status_code == 422

    engine = create_engine()
    try:
        async with create_session_factory(engine)() as session:
            count = (
                await session.execute(select(func.count()).select_from(IngestionJob))
            ).scalar_one()
        assert count == 0, "a rejected request must never create a job"
    finally:
        await engine.dispose()
