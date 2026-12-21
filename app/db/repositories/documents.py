"""Document repository. Participates in the caller's session/transaction — never commits."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.document import Document
from app.documents.enums import DocumentStatus, DocumentType


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_id(self, document_id: int) -> Document | None:
        return await self.session.get(Document, document_id)

    async def get_by_slug(self, slug: str) -> Document | None:
        stmt = select(Document).where(Document.slug == slug)
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def lock_by_id(self, document_id: int) -> Document | None:
        """SELECT ... FOR UPDATE — for concurrency-safe version decisions."""
        stmt = (
            select(Document).where(Document.id == document_id).with_for_update()
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def create(self, document: Document) -> Document:
        self.session.add(document)
        await self.session.flush()
        return document

    async def list(
        self,
        *,
        limit: int,
        offset: int,
        technology: str | None = None,
        document_type: DocumentType | None = None,
        status: DocumentStatus | None = None,
    ) -> tuple[list[Document], int]:
        stmt = select(Document)
        if technology is not None:
            stmt = stmt.where(Document.technology == technology)
        if document_type is not None:
            stmt = stmt.where(Document.document_type == document_type)
        if status is not None:
            stmt = stmt.where(Document.status == status)

        total = (
            await self.session.execute(select(func.count()).select_from(stmt.subquery()))
        ).scalar_one()
        rows = await self.session.execute(
            stmt.order_by(Document.id.desc()).limit(limit).offset(offset)
        )
        return list(rows.scalars().all()), total

    async def count_versions(self, document_id: int) -> int:
        from app.db.models.document import DocumentVersion

        stmt = (
            select(func.count())
            .select_from(DocumentVersion)
            .where(DocumentVersion.document_id == document_id)
        )
        return (await self.session.execute(stmt)).scalar_one()
