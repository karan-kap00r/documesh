"""Document service: read models, listing, and soft-delete (archive)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.db.models.document import Document
from app.db.repositories import (
    ChunkRepository,
    DocumentRepository,
    DocumentVersionRepository,
)
from app.documents.enums import DocumentStatus, DocumentType

logger = structlog.get_logger(__name__)


class DocumentService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.documents = DocumentRepository(session)
        self.versions = DocumentVersionRepository(session)
        self.chunks = ChunkRepository(session)

    async def get_detail(self, document_id: int) -> dict[str, Any]:
        document = await self.documents.get_by_id(document_id)
        if document is None:
            raise NotFoundError("Document not found.")

        version_count = await self.documents.count_versions(document_id)
        active = await self.versions.get_active_version(document_id)
        active_summary = None
        if active is not None:
            active_summary = {
                "id": active.id,
                "version_number": active.version_number,
                "content_hash": active.content_hash,
                "status": active.status.value,
                "created_at": active.created_at,
                "chunk_count": await self.chunks.count_for_version(active.id),
            }
        return {
            "document": document,
            "version_count": version_count,
            "active_version": active_summary,
        }

    async def list_documents(
        self,
        *,
        limit: int,
        offset: int,
        technology: str | None = None,
        document_type: DocumentType | None = None,
        status: DocumentStatus | None = None,
    ) -> tuple[list[Document], int]:
        return await self.documents.list(
            limit=limit,
            offset=offset,
            technology=technology,
            document_type=document_type,
            status=status,
        )

    async def list_versions(self, document_id: int) -> list[Any]:
        if await self.documents.get_by_id(document_id) is None:
            raise NotFoundError("Document not found.")
        return await self.versions.list_versions(document_id)

    async def chunks_for_document(
        self,
        document_id: int,
        *,
        version_number: int | None,
        limit: int,
        offset: int,
    ) -> tuple[list[Any], int, int]:
        """Returns (chunks, total, version_id). Defaults to the active version."""
        if await self.documents.get_by_id(document_id) is None:
            raise NotFoundError("Document not found.")

        if version_number is None:
            version = await self.versions.get_active_version(document_id)
        else:
            version = await self.versions.get_by_number(document_id, version_number)

        if version is None:
            raise NotFoundError("Document version not found.")

        chunks, total = await self.chunks.list_for_version(
            version.id, limit=limit, offset=offset
        )
        return chunks, total, version.id

    async def archive(self, document_id: int) -> Document:
        """Soft-delete: set status ARCHIVED. Idempotent; never hard-deletes."""
        document = await self.documents.get_by_id(document_id)
        if document is None:
            raise NotFoundError("Document not found.")
        if document.status != DocumentStatus.ARCHIVED:
            document.status = DocumentStatus.ARCHIVED
            document.updated_at = datetime.now(UTC)
            await self.session.commit()
            logger.info("document_archived", document_id=document.id, slug=document.slug)
        return document
