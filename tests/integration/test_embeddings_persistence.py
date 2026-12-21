"""Embedding persistence and worker integration tests."""

from __future__ import annotations

import pytest
from sqlalchemy import select, text

from app.core.config import get_settings
from app.db.models.document import Chunk, DocumentVersion
from app.documents.enums import IngestionJobStatus
from app.embeddings.fake import DeterministicFakeProvider
from app.embeddings.service import EmbeddingService
from app.ingestion.jobs.schemas import IngestionPayload
from app.ingestion.jobs.service import IngestionJobService
from app.ingestion.service import IngestionService
from app.workers.ingestion import IngestionWorker
from tests.conftest import document_payload

pytestmark = pytest.mark.asyncio

#: Must match the physical column type created by migration 0006, which is
#: derived from EMBEDDING_DIMENSION. Using a different value here is rejected by
#: PostgreSQL — that is the intended guard, so the tests honour the setting.
DIMENSION = get_settings().EMBEDDING_DIMENSION


def _embedder(**kwargs: object) -> EmbeddingService:
    return EmbeddingService(
        DeterministicFakeProvider(dimension=DIMENSION),
        batch_size=kwargs.get("batch_size", 32),  # type: ignore[arg-type]
    )


def _payload(**overrides: object) -> IngestionPayload:
    return IngestionPayload.model_validate(document_payload(**overrides))


async def _ingest_direct(sf, embedder: EmbeddingService | None, **overrides: object):
    payload = document_payload(**overrides)
    async with sf() as session:
        service = IngestionService(session, embedder=embedder)
        return await service.ingest(
            title=payload["title"],
            slug=payload["slug"],
            technology=payload["technology"],
            document_type=payload["document_type"],
            source_type=payload["source_type"],
            source_uri=payload["source_uri"],
            content_format=payload["content_format"],
            content=payload["content"],
            metadata=payload["metadata"],
        )


async def _chunks_for(sf, version_id: int) -> list[Chunk]:
    async with sf() as session:
        rows = await session.execute(
            select(Chunk)
            .where(Chunk.document_version_id == version_id)
            .order_by(Chunk.chunk_index)
        )
        return list(rows.scalars().all())


# ------------------------------------------------------------------ persistence


async def test_chunks_persist_with_embeddings(test_session_factory) -> None:
    result = await _ingest_direct(test_session_factory, _embedder())
    chunks = await _chunks_for(test_session_factory, result.version.id)

    assert chunks, "expected at least one chunk"
    for chunk in chunks:
        assert chunk.embedding is not None
        assert len(chunk.embedding) == DIMENSION
        assert chunk.embedding_provider == "fake"
        assert chunk.embedding_model == "fake-deterministic"
        assert chunk.embedded_at is not None


async def test_embedding_matches_chunk_text(test_session_factory) -> None:
    """The stored vector is the deterministic function of *this* chunk's text."""
    result = await _ingest_direct(test_session_factory, _embedder())
    chunks = await _chunks_for(test_session_factory, result.version.id)
    provider = DeterministicFakeProvider(dimension=DIMENSION)

    for chunk in chunks:
        expected = provider._vector_for(chunk.content)
        assert chunk.embedding == pytest.approx(expected, abs=1e-6)


async def test_without_embedder_chunks_have_no_vector(test_session_factory) -> None:
    """Steps 2/3 behaviour is preserved when no embedder is supplied."""
    result = await _ingest_direct(test_session_factory, None)
    chunks = await _chunks_for(test_session_factory, result.version.id)
    assert all(c.embedding is None for c in chunks)
    assert all(c.embedding_provider is None for c in chunks)


async def test_preexisting_chunks_without_embeddings_are_safe(
    test_session_factory,
) -> None:
    """A chunk from before Step 4 (embedding NULL) coexists with new ones."""
    old = await _ingest_direct(test_session_factory, None)
    old_chunks = await _chunks_for(test_session_factory, old.version.id)
    assert all(c.embedding is None for c in old_chunks)

    # A new document ingests with embeddings; the old rows are untouched.
    await _ingest_direct(test_session_factory, _embedder(), slug="new-doc")

    async with test_session_factory() as session:
        missing = (
            await session.execute(
                text("SELECT count(*) FROM chunks WHERE embedding IS NULL")
            )
        ).scalar_one()
    assert missing == len(old_chunks)


async def test_duplicate_ingest_regenerates_nothing(test_session_factory) -> None:
    embedder = _embedder()
    assert isinstance(embedder.provider, DeterministicFakeProvider)

    first = await _ingest_direct(test_session_factory, embedder)
    calls_after_first = embedder.provider.call_count

    second = await _ingest_direct(test_session_factory, embedder)

    assert second.duplicate is True
    assert second.version.id == first.version.id
    assert embedder.provider.call_count == calls_after_first, (
        "a duplicate must not call the embedding provider"
    )

    async with test_session_factory() as session:
        versions = (await session.execute(select(DocumentVersion))).scalars().all()
    assert len(versions) == 1


# --------------------------------------------------------------- worker flow


async def _worker(sf, embedder: EmbeddingService | None) -> IngestionWorker:
    return IngestionWorker(
        sf,
        poll_interval=0.01,
        processing_timeout=60,
        recovery_interval=0.0,
        embedder=embedder,
    )


async def _enqueue(sf, **overrides: object) -> int:
    async with sf() as session:
        job, _ = await IngestionJobService(session).enqueue(_payload(**overrides))
        return job.id


async def _drain(sf, worker: IngestionWorker, max_jobs: int = 10) -> int:
    processed = 0
    for _ in range(max_jobs):
        claimed = await worker._claim_one()
        if claimed is None:
            break
        await worker._process(claimed[0])
        processed += 1
    return processed


async def test_worker_completes_job_and_embeds_all_chunks(
    test_session_factory,
) -> None:
    job_id = await _enqueue(test_session_factory, slug="worker-embed")
    worker = await _worker(test_session_factory, _embedder())
    await _drain(test_session_factory, worker)

    async with test_session_factory() as session:
        from app.db.models.document import IngestionJob

        job = await session.get(IngestionJob, job_id)
        assert job is not None
        assert job.status == IngestionJobStatus.COMPLETED
        assert job.document_version_id is not None
        version_id = job.document_version_id

    chunks = await _chunks_for(test_session_factory, version_id)
    assert chunks
    assert all(c.embedding is not None for c in chunks)


async def test_worker_retries_on_transient_embedding_failure(
    test_session_factory, monkeypatch
) -> None:
    from app.embeddings.base import EmbeddingTransientError
    from app.embeddings.service import EmbeddingService as Svc

    job_id = await _enqueue(test_session_factory, slug="transient-embed")

    async def boom(self: Svc, texts: list[str]) -> list[list[float]]:
        raise EmbeddingTransientError("provider timeout")

    monkeypatch.setattr(Svc, "embed_texts", boom)

    worker = await _worker(test_session_factory, _embedder())
    await _drain(test_session_factory, worker)

    async with test_session_factory() as session:
        from app.db.models.document import IngestionJob

        job = await session.get(IngestionJob, job_id)
        assert job is not None
        assert job.status == IngestionJobStatus.PENDING, "transient → retry"
        assert job.attempt_count == 1
        assert job.error_code == "EmbeddingTransientError"


async def test_worker_fails_immediately_on_permanent_embedding_failure(
    test_session_factory, monkeypatch
) -> None:
    from app.embeddings.base import EmbeddingPermanentError
    from app.embeddings.service import EmbeddingService as Svc

    job_id = await _enqueue(test_session_factory, slug="permanent-embed")

    async def boom(self: Svc, texts: list[str]) -> list[list[float]]:
        raise EmbeddingPermanentError("invalid api key")

    monkeypatch.setattr(Svc, "embed_texts", boom)

    worker = await _worker(test_session_factory, _embedder())
    await _drain(test_session_factory, worker)

    async with test_session_factory() as session:
        from app.db.models.document import IngestionJob

        job = await session.get(IngestionJob, job_id)
        assert job is not None
        assert job.status == IngestionJobStatus.FAILED
        assert job.attempt_count == 1, "permanent errors are not retried"
        assert job.error_code == "EmbeddingPermanentError"


async def test_invalid_vector_persists_nothing(test_session_factory, monkeypatch) -> None:
    """A malformed provider response must leave zero chunks behind."""
    from app.embeddings.base import EmbeddingResponseError
    from app.embeddings.service import EmbeddingService as Svc

    job_id = await _enqueue(test_session_factory, slug="bad-vector")

    async def wrong_dim(self: Svc, texts: list[str]) -> list[list[float]]:
        raise EmbeddingResponseError("dimension mismatch")

    monkeypatch.setattr(Svc, "embed_texts", wrong_dim)

    worker = await _worker(test_session_factory, _embedder())
    await _drain(test_session_factory, worker)

    async with test_session_factory() as session:
        chunks = (await session.execute(select(Chunk))).scalars().all()
        docs = (await session.execute(text("SELECT count(*) FROM documents"))).scalar_one()
        from app.db.models.document import IngestionJob

        job = await session.get(IngestionJob, job_id)

    assert chunks == [], "no chunks may survive a failed embedding"
    assert docs == 0, "the document insert must roll back too"
    assert job is not None and job.status == IngestionJobStatus.PENDING


async def test_retry_after_failure_creates_no_duplicates(
    test_session_factory, monkeypatch
) -> None:
    from app.embeddings.base import EmbeddingTransientError
    from app.embeddings.service import EmbeddingService as Svc

    job_id = await _enqueue(test_session_factory, slug="retry-embed")

    original = Svc.embed_texts
    calls = {"n": 0}

    async def fail_once(self: Svc, texts: list[str]) -> list[list[float]]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise EmbeddingTransientError("first attempt fails")
        return await original(self, texts)

    monkeypatch.setattr(Svc, "embed_texts", fail_once)

    worker = await _worker(test_session_factory, _embedder())
    await _drain(test_session_factory, worker)  # attempt 1 fails

    # Make the retry immediately available and drain again.
    from datetime import UTC, datetime

    from sqlalchemy import update

    from app.db.models.document import IngestionJob

    async with test_session_factory() as session:
        await session.execute(
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(available_at=datetime.now(UTC))
        )
        await session.commit()

    await _drain(test_session_factory, worker)

    async with test_session_factory() as session:
        job = await session.get(IngestionJob, job_id)
        versions = (await session.execute(select(DocumentVersion))).scalars().all()
        chunks = (await session.execute(select(Chunk))).scalars().all()

    assert job is not None and job.status == IngestionJobStatus.COMPLETED
    assert job.attempt_count == 2
    assert len(versions) == 1, "a retry must not create a second version"
    assert all(c.embedding is not None for c in chunks)
    assert len({(c.document_version_id, c.chunk_index) for c in chunks}) == len(chunks)
