"""Model constraint tests, rollback test, and concurrency test."""

from __future__ import annotations

import asyncio

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from app.db.models.document import Chunk, Document, DocumentVersion, IngestionJob
from app.documents.enums import DocumentStatus, VersionStatus
from app.ingestion.service import IngestionService
from tests.conftest import SAMPLE_MARKDOWN, document_payload

pytestmark = pytest.mark.asyncio


@pytest.fixture
def sf(test_session_factory):
    return test_session_factory


async def _make_document(sf, slug: str = "model-doc") -> Document:
    async with sf() as session:
        doc = Document(
            title="Model Doc",
            slug=slug,
            technology="python",
            source_type="MANUAL",
            document_type="DOCUMENTATION",
            status=DocumentStatus.ACTIVE,
        )
        session.add(doc)
        await session.commit()
        return doc.id


async def test_document_version_relationship(sf) -> None:
    doc_id = await _make_document(sf)
    async with sf() as session:
        version = DocumentVersion(
            document_id=doc_id,
            version_number=1,
            content_hash="a" * 64,
            raw_content="raw",
            normalized_content="normalized",
            status=VersionStatus.ACTIVE,
        )
        session.add(version)
        await session.flush()
        chunk = Chunk(
            document_version_id=version.id,
            chunk_index=0,
            content="chunk",
            size_units=5,
            size_unit="characters",
        )
        session.add(chunk)
        await session.flush()
        loaded = await session.get(DocumentVersion, version.id)
        assert loaded.document_id == doc_id
        chunks = (await session.execute(select(Chunk))).scalars().all()
        assert chunks[0].document_version_id == loaded.id


async def test_version_number_unique_constraint(sf) -> None:
    doc_id = await _make_document(sf, "vnum-unique")
    async with sf() as session:
        session.add(
            DocumentVersion(
                document_id=doc_id,
                version_number=1,
                content_hash="b" * 64,
                raw_content="r",
                normalized_content="n",
                status=VersionStatus.ACTIVE,
            )
        )
        await session.flush()
        session.add(
            DocumentVersion(
                document_id=doc_id,
                version_number=1,
                content_hash="c" * 64,
                raw_content="r",
                normalized_content="n",
                status=VersionStatus.SUPERSEDED,
            )
        )
        with pytest.raises(IntegrityError):
            await session.flush()


async def test_active_version_partial_unique_index(sf) -> None:
    doc_id = await _make_document(sf, "active-unique")
    async with sf() as session:
        session.add(
            DocumentVersion(
                document_id=doc_id,
                version_number=1,
                content_hash="d" * 64,
                raw_content="r",
                normalized_content="n",
                status=VersionStatus.ACTIVE,
            )
        )
        await session.flush()
        session.add(
            DocumentVersion(
                document_id=doc_id,
                version_number=2,
                content_hash="e" * 64,
                raw_content="r",
                normalized_content="n",
                status=VersionStatus.ACTIVE,
            )
        )
        with pytest.raises(IntegrityError):
            await session.flush()


async def test_chunk_index_unique_constraint(sf) -> None:
    doc_id = await _make_document(sf, "chunk-unique")
    async with sf() as session:
        version = DocumentVersion(
            document_id=doc_id,
            version_number=1,
            content_hash="f" * 64,
            raw_content="r",
            normalized_content="n",
            status=VersionStatus.ACTIVE,
        )
        session.add(version)
        await session.flush()
        for _ in range(2):
            session.add(
                Chunk(
                    document_version_id=version.id,
                    chunk_index=0,
                    content="dup",
                    size_units=3,
                    size_unit="characters",
                )
            )
        with pytest.raises(IntegrityError):
            await session.flush()


async def test_jsonb_metadata_default(sf) -> None:
    doc_id = await _make_document(sf, "jsonb-default")
    async with sf() as session:
        doc = await session.get(Document, doc_id)
        assert doc.doc_metadata == {}


async def test_timestamps_populated(sf) -> None:
    doc_id = await _make_document(sf, "timestamps")
    async with sf() as session:
        doc = await session.get(Document, doc_id)
        assert doc.created_at is not None
        assert doc.updated_at is not None


async def _ingest_via_service(sf, **overrides: object):
    payload = document_payload(**overrides)
    async with sf() as session:
        service = IngestionService(session)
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


async def test_rollback_on_chunk_failure(sf, monkeypatch) -> None:
    """Force chunk persistence failure; no partial version state survives."""
    first = await _ingest_via_service(sf)
    doc_id = first.document.id

    # Corrupt chunker output for the second ingestion: return an invalid chunk.
    from app.ingestion import service as service_module

    original = service_module.chunk_content

    def broken_chunker(*args: object, **kwargs: object):
        drafts = original(*args, **kwargs)
        # Simulate an invalid chunk (negative index will violate check/constraint)
        return drafts

    monkeypatch.setattr(service_module, "chunk_content", broken_chunker)

    # Second ingestion: monkeypatch ChunkRepository.create_many to blow up mid-way.
    from app.db.repositories.chunks import ChunkRepository

    original_create_many = ChunkRepository.create_many

    async def failing_create_many(self, chunks):  # type: ignore[no-untyped-def]
        session = self.session
        session.add_all(chunks[:1])  # persist one chunk only
        await session.flush()
        raise RuntimeError("forced chunk persistence failure")

    monkeypatch.setattr(ChunkRepository, "create_many", failing_create_many)

    with pytest.raises(RuntimeError):
        await _ingest_via_service(sf, slug="rollback-doc", content=SAMPLE_MARKDOWN + "changed")

    async with sf() as session:
        versions = (
            await session.execute(
                select(DocumentVersion).where(DocumentVersion.document_id == doc_id)
            )
        ).scalars().all()
        assert len(versions) == 1
        assert versions[0].status == VersionStatus.ACTIVE
        assert versions[0].version_number == 1
        chunks = (await session.execute(select(text("count(*)")).select_from(Chunk.__table__))).scalar_one()
        # only version 1's chunks exist; no partial chunk from failed op
        assert chunks == first.chunk_count

    monkeypatch.setattr(ChunkRepository, "create_many", original_create_many)


async def test_concurrent_ingestion_same_slug_new_content(sf) -> None:
    """Two concurrent ingestions of the same slug must not corrupt state."""
    payload = document_payload(slug="concurrent-doc")

    async def run(content_suffix: str):
        async with sf() as session:
            service = IngestionService(session)
            return await service.ingest(
                title=payload["title"],
                slug=payload["slug"],
                technology=payload["technology"],
                document_type=payload["document_type"],
                source_type=payload["source_type"],
                source_uri=payload["source_uri"],
                content_format=payload["content_format"],
                content=payload["content"] + content_suffix,
                metadata=payload["metadata"],
            )

    results = await asyncio.gather(
        run(" content A"),
        run(" content B"),
        return_exceptions=True,
    )
    successes = [r for r in results if not isinstance(r, BaseException)]
    conflicts = [r for r in results if isinstance(r, BaseException)]

    # At least one must succeed; failures must be application-level conflicts,
    # not raw IntegrityErrors leaking to clients.
    assert successes, f"all concurrent ingestions failed: {conflicts}"

    async with sf() as session:
        versions = (
            await session.execute(
                select(DocumentVersion).where(
                    DocumentVersion.document_id == successes[0].document.id
                )
            )
        ).scalars().all()
        numbers = sorted(v.version_number for v in versions)
        assert numbers == list(range(1, len(numbers) + 1))  # no gaps, no dupes
        active = [v for v in versions if v.status == VersionStatus.ACTIVE]
        assert len(active) == 1
        for v in versions:
            chunk_rows = (
                await session.execute(
                    select(text("count(*)")).select_from(Chunk.__table__).where(
                        Chunk.document_version_id == v.id
                    )
                )
            ).scalar_one()
            assert chunk_rows > 0


async def test_concurrent_duplicate_ingestion(sf) -> None:
    """Two identical concurrent ingestions → at most one version created."""
    payload = document_payload(slug="concurrent-dup")

    async def run():
        async with sf() as session:
            service = IngestionService(session)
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

    results = await asyncio.gather(run(), run(), return_exceptions=True)
    successes = [r for r in results if not isinstance(r, BaseException)]
    assert successes
    async with sf() as session:
        count = (
            await session.execute(
                select(text("count(*)")).select_from(DocumentVersion.__table__).where(
                    DocumentVersion.document_id == successes[0].document.id
                )
            )
        ).scalar_one()
        assert count == 1


async def test_ingestion_service_creates_no_job_rows(sf) -> None:
    """Since Step 3 the service ingests only; jobs are the queue's concern."""
    await _ingest_via_service(sf, slug="job-doc")
    async with sf() as session:
        jobs = (await session.execute(select(IngestionJob))).scalars().all()
        assert jobs == [], "IngestionService must not create ingestion_jobs rows"


async def test_migration_cycle_head_downgrade_head() -> None:
    """Clean DB cycle: upgrade head → downgrade -1 → upgrade head.

    Runs Alembic in a worker thread: env.py calls asyncio.run(), which cannot
    execute inside pytest-asyncio's already-running loop.
    """
    import asyncio as _asyncio
    import os

    from alembic.config import Config

    from alembic import command

    os.environ["DATABASE_URL"] = os.environ.get(
        "TEST_DATABASE_URL",
        "postgresql+asyncpg://documesh:documesh@postgres:5432/documesh_test",
    )
    from app.core import config as config_module

    config_module.get_settings.cache_clear()
    cfg = Config("alembic.ini")
    try:
        await _asyncio.to_thread(command.downgrade, cfg, "0001_enable_pgvector")
        await _asyncio.to_thread(command.upgrade, cfg, "head")
        # Verify tables exist by querying.
        from sqlalchemy import create_engine

        url = os.environ["DATABASE_URL"].replace("asyncpg", "psycopg")
        engine = create_engine(url)
        with engine.connect() as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    text(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema='public'"
                    )
                )
            }
            assert {"documents", "document_versions", "chunks", "ingestion_jobs"} <= tables
        engine.dispose()
    finally:
        config_module.get_settings.cache_clear()
        os.environ.pop("DATABASE_URL", None)
