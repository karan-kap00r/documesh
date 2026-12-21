"""DocumentVersion repository. Never commits; participates in caller's transaction."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.document import DocumentVersion
from app.documents.enums import VersionStatus


class DocumentVersionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_active_version(self, document_id: int) -> DocumentVersion | None:
        stmt = select(DocumentVersion).where(
            DocumentVersion.document_id == document_id,
            DocumentVersion.status == VersionStatus.ACTIVE,
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def get_by_number(
        self, document_id: int, version_number: int
    ) -> DocumentVersion | None:
        stmt = select(DocumentVersion).where(
            DocumentVersion.document_id == document_id,
            DocumentVersion.version_number == version_number,
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def next_version_number(self, document_id: int) -> int:
        """Next sequential version number.

        Safe because the caller holds a row lock on the document; the
        ``UNIQUE(document_id, version_number)`` constraint is the backstop.
        """
        stmt = select(func.coalesce(func.max(DocumentVersion.version_number), 0)).where(
            DocumentVersion.document_id == document_id
        )
        return int((await self.session.execute(stmt)).scalar_one()) + 1

    async def create(self, version: DocumentVersion) -> DocumentVersion:
        self.session.add(version)
        await self.session.flush()
        return version

    async def supersede_active(self, active: DocumentVersion) -> DocumentVersion:
        """Mark the given ACTIVE version SUPERSEDED (caller holds document lock)."""
        active.status = VersionStatus.SUPERSEDED
        active.superseded_at = datetime.now(UTC)
        await self.session.flush()
        return active

    async def list_versions(self, document_id: int) -> list[DocumentVersion]:
        stmt = (
            select(DocumentVersion)
            .where(DocumentVersion.document_id == document_id)
            .order_by(DocumentVersion.version_number.desc())
        )
        return list((await self.session.execute(stmt)).scalars().all())
