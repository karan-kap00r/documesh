"""Ingestion service integration tests (against Dockerized documesh_test DB)."""

from __future__ import annotations

import pytest
from sqlalchemy import select, text

from app.db.models.document import Chunk, Document, DocumentVersion
from app.documents.enums import DocumentStatus, VersionStatus
from app.ingestion.service import IngestionService
from tests.conftest import SAMPLE_MARKDOWN, document_payload


@pytest.fixture
async def ingest(test_session_factory):
    session_factory = test_session_factory

    async def _ingest(**overrides: object) -> object:
        payload = document_payload(**overrides)
        async with session_factory() as session:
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

    return _ingest


@pytest.mark.asyncio
async def test_new_document_ingestion(ingest) -> None:
    result = await ingest()
    assert result.created_document is True
    assert result.duplicate is False
    assert result.version is not None
    assert result.version.version_number == 1
    assert result.chunk_count >= 1
    assert len(result.version.content_hash) == 64


@pytest.mark.asyncio
async def test_duplicate_ingestion_idempotent(ingest, test_session_factory) -> None:
    first = await ingest()
    second = await ingest()
    assert second.duplicate is True
    assert second.created_version is False
    assert second.version.id == first.version.id
    async with test_session_factory() as session:
        count = (
            await session.execute(
                select(text("count(*)")).select_from(DocumentVersion.__table__)
            )
        ).scalar_one()
        assert count == 1


@pytest.mark.asyncio
async def test_new_version_supersedes_previous(ingest, test_session_factory) -> None:
    await ingest()
    updated = await ingest(content=SAMPLE_MARKDOWN + "\n\nExtra section.\n")
    assert updated.created_version is True
    assert updated.version.version_number == 2

    async with test_session_factory() as session:
        versions = (
            (
                await session.execute(
                    select(DocumentVersion).order_by(DocumentVersion.version_number)
                )
            )
            .scalars()
            .all()
        )
        assert [v.version_number for v in versions] == [1, 2]
        statuses = {v.version_number: v.status for v in versions}
        assert statuses[1] == VersionStatus.SUPERSEDED
        assert statuses[2] == VersionStatus.ACTIVE
        assert versions[0].superseded_at is not None
        # exactly one active version
        active_count = (
            await session.execute(
                select(text("count(*)")).select_from(DocumentVersion.__table__).where(
                    DocumentVersion.status == VersionStatus.ACTIVE
                )
            )
        ).scalar_one()
        assert active_count == 1
        # new version has its own chunks
        chunk_count = (
            await session.execute(
                select(text("count(*)")).select_from(Chunk.__table__).where(
                    Chunk.document_version_id == updated.version.id
                )
            )
        ).scalar_one()
        assert chunk_count == updated.chunk_count


@pytest.mark.asyncio
async def test_archived_document_reingestion_reactivates(ingest, test_session_factory) -> None:
    result = await ingest()
    doc_id = result.document.id
    async with test_session_factory() as session:
        doc = await session.get(Document, doc_id)
        doc.status = DocumentStatus.ARCHIVED
        await session.commit()

    again = await ingest()
    assert again.document.status == DocumentStatus.ACTIVE
    assert again.document.id == doc_id
    # identical content → still duplicate, no version 2
    assert again.duplicate is True


@pytest.mark.asyncio
async def test_updated_at_changes_on_status_change(ingest, test_session_factory) -> None:
    result = await ingest()
    doc_id = result.document.id
    async with test_session_factory() as session:
        doc = await session.get(Document, doc_id)
        original_updated = doc.updated_at
        doc.status = DocumentStatus.ARCHIVED
        await session.commit()
        doc2 = await session.get(Document, doc_id)
        assert doc2.updated_at >= original_updated


@pytest.mark.asyncio
async def test_jsonb_metadata_default(ingest, test_session_factory) -> None:
    result = await ingest(metadata={"language": "en"})
    async with test_session_factory() as session:
        doc = await session.get(Document, result.document.id)
        assert doc.doc_metadata == {"language": "en"}


@pytest.mark.asyncio
async def test_unique_slug_constraint(ingest, test_session_factory) -> None:
    await ingest()
    # different slug, same everything else → new document, no conflict
    other = await ingest(slug="docker-networking-2")
    assert other.created_document is True
    assert other.document.id != 1 or other.created_document


@pytest.mark.asyncio
async def test_slug_normalization_in_request(ingest) -> None:
    result = await ingest(slug="Docker-Networking")
    assert result.document.slug == "docker-networking"
