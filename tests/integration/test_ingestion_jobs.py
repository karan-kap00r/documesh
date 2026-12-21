"""Document-level invariants around ingestion (Step 2 hardenings).

The ingestion *job* lifecycle is owned by the worker since Step 3 and is
covered in ``test_job_queue.py``. These tests stay focused on the document,
version and ``updated_at`` behaviour produced by the ingestion service.
"""

from __future__ import annotations

import pytest

from app.documents.enums import DocumentStatus
from app.ingestion.service import IngestionService
from tests.conftest import SAMPLE_MARKDOWN, document_payload

pytestmark = pytest.mark.asyncio


async def _ingest(sf, **overrides: object):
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


async def test_updated_at_changes_when_new_version_arrives(test_session_factory) -> None:
    first = await _ingest(test_session_factory)
    before = first.document.updated_at

    second = await _ingest(
        test_session_factory, content=SAMPLE_MARKDOWN + "\n\nAppended paragraph.\n"
    )
    assert second.version.version_number == 2
    assert second.document.updated_at > before, "updated_at must advance on new version"


async def test_updated_at_changes_on_archive(test_session_factory) -> None:
    result = await _ingest(test_session_factory)
    doc_id = result.document.id
    before = result.document.updated_at

    async with test_session_factory() as session:
        from app.documents.service import DocumentService

        archived = await DocumentService(session).archive(doc_id)
        assert archived.status == DocumentStatus.ARCHIVED
        assert archived.updated_at > before


async def test_new_document_reactivation_keeps_single_document(test_session_factory) -> None:
    result = await _ingest(test_session_factory)
    doc_id = result.document.id

    async with test_session_factory() as session:
        from app.documents.service import DocumentService

        await DocumentService(session).archive(doc_id)

    # Different content for the archived slug → new version, reactivated.
    again = await _ingest(
        test_session_factory, content=SAMPLE_MARKDOWN + "\n\nNew section.\n"
    )
    assert again.document.id == doc_id
    assert again.document.status == DocumentStatus.ACTIVE
    assert again.version.version_number == 2


async def test_duplicate_ingest_is_idempotent_at_data_level(test_session_factory) -> None:
    first = await _ingest(test_session_factory)
    second = await _ingest(test_session_factory)  # identical content
    assert second.duplicate is True
    assert second.version.id == first.version.id
