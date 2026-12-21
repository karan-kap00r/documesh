"""Ingestion service: owns the transaction boundary for document ingestion.

Flow
----
validate size → normalize → hash → resolve document (insert with savepoint
retry on slug race) → lock document row → duplicate/version decision →
supersede previous ACTIVE version → create next ACTIVE version → chunk →
persist chunks → COMMIT.

Any failure rolls back the whole operation, so a partially ingested document
(version without chunks, chunks without version) can never survive.

Job lifecycle is NOT this service's concern
-------------------------------------------
Since Step 3 the ingestion job (queue item) is created by the API and
completed/failed by the worker. This service therefore records no job rows of
its own — it only ingests. The ``on_result`` hook lets a caller (the worker)
link the resulting document/version back onto its job inside the *same*
transaction that persists the document, so job and document can never
disagree.

Concurrency
-----------
* ``documents.slug`` is UNIQUE. A concurrent insert of the same new slug is
  caught via a SAVEPOINT and retried as an update path.
* For an existing document the row is locked with ``SELECT ... FOR UPDATE``
  before computing the next version number, so two requests cannot pick the
  same ``version_number``. The DB also enforces
  ``UNIQUE(document_id, version_number)`` and a partial unique index allowing
  at most one ACTIVE version — defence in depth.

Duplicate handling
------------------
Re-ingesting identical *normalized* content returns the existing state with
``duplicate=True``; no version and no chunks are created. Retrying a job is
therefore idempotent at the data level.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import structlog
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    PayloadTooLargeError,
    ValidationError,
)
from app.db.models.document import Chunk, Document, DocumentVersion
from app.db.repositories import (
    ChunkRepository,
    DocumentRepository,
    DocumentVersionRepository,
)
from app.documents.enums import (
    ContentFormat,
    DocumentStatus,
    DocumentType,
    SourceType,
    VersionStatus,
)
from app.embeddings.service import EmbeddingService
from app.ingestion.chunker import SIZE_UNIT, ChunkDraft, chunk_content
from app.ingestion.hashing import content_hash
from app.ingestion.normalizer import normalize_content

logger = structlog.get_logger(__name__)

IngestResultHook = Callable[["IngestionResult"], Awaitable[None]]


@dataclass
class IngestionResult:
    document: Document
    version: DocumentVersion | None
    chunk_count: int
    created_document: bool
    created_version: bool
    duplicate: bool


class IngestionService:
    def __init__(
        self,
        session: AsyncSession,
        *,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.session = session
        # Optional: when absent the service behaves exactly as in Steps 2/3
        # (no embeddings produced). The worker always supplies one.
        self.embedder = embedder
        self.documents = DocumentRepository(session)
        self.versions = DocumentVersionRepository(session)
        self.chunks = ChunkRepository(session)

    async def ingest(
        self,
        *,
        title: str,
        slug: str,
        technology: str,
        document_type: DocumentType | str,
        source_type: SourceType | str,
        source_uri: str | None,
        content_format: ContentFormat | str,
        content: str,
        metadata: dict[str, Any],
        on_result: IngestResultHook | None = None,
    ) -> IngestionResult:
        """Ingest a document atomically.

        ``on_result`` runs inside the same transaction, immediately before
        commit. The worker uses it to stamp the succeeded job with the
        resulting document/version ids.
        """
        settings = get_settings()

        # Canonical normalization at the service boundary (defence in depth;
        # the API schema validates and normalizes too).
        title = title.strip()
        slug = slug.strip().lower()
        technology = technology.strip().lower()
        content_format = ContentFormat(content_format)
        document_type = DocumentType(document_type)
        source_type = SourceType(source_type)

        if not title:
            raise ValidationError("title must not be blank.")
        if not slug:
            raise ValidationError("slug must not be blank.")
        if not technology:
            raise ValidationError("technology must not be blank.")

        content_bytes = len(content.encode("utf-8"))
        if content_bytes > settings.MAX_DOCUMENT_SIZE_BYTES:
            raise PayloadTooLargeError(
                f"Document content is {content_bytes} bytes; "
                f"limit is {settings.MAX_DOCUMENT_SIZE_BYTES}."
            )

        started = time.perf_counter()
        logger.info(
            "document_ingestion_started",
            slug=slug,
            technology=technology,
            content_format=content_format.value,
            content_bytes=content_bytes,
        )

        try:
            result = await self._ingest_inner(
                title=title,
                slug=slug,
                technology=technology,
                document_type=document_type,
                source_type=source_type,
                source_uri=source_uri,
                content_format=content_format,
                content=content,
                metadata=metadata,
            )
            if on_result is not None:
                await on_result(result)
            await self.session.commit()
        except Exception as exc:
            await self.session.rollback()
            logger.exception(
                "document_ingestion_failed",
                slug=slug,
                error_code=type(exc).__name__,
            )
            raise

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "document_ingestion_completed",
            document_id=result.document.id,
            document_version_id=result.version.id if result.version else None,
            version_number=result.version.version_number if result.version else None,
            chunk_count=result.chunk_count,
            duplicate=result.duplicate,
            created_document=result.created_document,
            created_version=result.created_version,
            duration_ms=duration_ms,
        )
        return result

    async def _ingest_inner(
        self,
        *,
        title: str,
        slug: str,
        technology: str,
        document_type: DocumentType,
        source_type: SourceType,
        source_uri: str | None,
        content_format: ContentFormat,
        content: str,
        metadata: dict[str, Any],
    ) -> IngestionResult:
        settings = get_settings()

        normalized = normalize_content(content)
        if not normalized.strip():
            raise ValidationError("Content is empty after normalization.")

        digest = content_hash(normalized)

        document, created_document = await self._resolve_document(
            title=title,
            slug=slug,
            technology=technology,
            document_type=document_type,
            source_type=source_type,
            source_uri=source_uri,
            metadata=metadata,
        )

        # Lock the document row: all version decisions happen under this lock.
        locked = await self.documents.lock_by_id(document.id)
        if locked is None:  # pragma: no cover - document deleted concurrently
            raise NotFoundError("Document not found.")
        document = locked

        if document.status == DocumentStatus.ARCHIVED:
            document.status = DocumentStatus.ACTIVE
            document.updated_at = datetime.now(UTC)
            logger.info("document_reactivated", document_id=document.id, slug=slug)

        active = await self.versions.get_active_version(document.id)

        if active is not None and active.content_hash == digest:
            logger.info(
                "document_duplicate_detected",
                document_id=document.id,
                document_version_id=active.id,
                version_number=active.version_number,
            )
            return IngestionResult(
                document=document,
                version=active,
                chunk_count=await self.chunks.count_for_version(active.id),
                created_document=False,
                created_version=False,
                duplicate=True,
            )

        chunk_drafts = chunk_content(
            normalized,
            chunk_size_chars=settings.CHUNK_SIZE_CHARS,
            chunk_overlap_chars=settings.CHUNK_OVERLAP_CHARS,
            content_format=content_format.value,
        )
        if not chunk_drafts:
            raise ValidationError("Chunking produced no usable chunks from non-empty content.")
        if len(chunk_drafts) > settings.MAX_CHUNKS_PER_DOCUMENT:
            raise PayloadTooLargeError(
                f"Chunk count {len(chunk_drafts)} exceeds "
                f"MAX_CHUNKS_PER_DOCUMENT={settings.MAX_CHUNKS_PER_DOCUMENT}."
            )
        logger.info(
            "document_chunking_completed",
            document_id=document.id,
            chunk_count=len(chunk_drafts),
        )

        # ---- Phase A: embed BEFORE opening any write work. ----------------
        # The external provider call must never run with the document row lock
        # or a long transaction held. The row lock acquired above is released
        # by the commit/rollback that follows this method; because embedding
        # happens here, that lock is held only across in-process work.
        vectors: list[list[float]] | None = None
        if self.embedder is not None:
            vectors = await self.embedder.embed_texts(
                [draft.content for draft in chunk_drafts]
            )
            if len(vectors) != len(chunk_drafts):  # pragma: no cover - service asserts
                raise ValidationError(
                    "Embedding count does not match chunk count."
                )

        if active is not None:
            await self.versions.supersede_active(active)
            logger.info(
                "document_version_superseded",
                document_id=document.id,
                document_version_id=active.id,
                version_number=active.version_number,
            )

        next_number = await self.versions.next_version_number(document.id)

        try:
            version = await self.versions.create(
                DocumentVersion(
                    document_id=document.id,
                    version_number=next_number,
                    content_hash=digest,
                    raw_content=content,
                    normalized_content=normalized,
                    status=VersionStatus.ACTIVE,
                )
            )
        except IntegrityError as exc:
            # Lost a race on (document_id, version_number) or the single-ACTIVE
            # partial index. Surfaced as a 409, never a 500.
            raise ConflictError(
                "Concurrent ingestion detected; a version was created by "
                "another request. Retry the request."
            ) from exc

        await self.chunks.create_many(
            [
                self._build_chunk(
                    version_id=version.id,
                    index=index,
                    draft=draft,
                    vector=vectors[index] if vectors is not None else None,
                    provider_name=(
                        self.embedder.provider_name if self.embedder else None
                    ),
                    model=self.embedder.model if self.embedder else None,
                )
                for index, draft in enumerate(chunk_drafts)
            ]
        )

        document.updated_at = datetime.now(UTC)

        logger.info(
            "document_version_created",
            document_id=document.id,
            document_version_id=version.id,
            version_number=next_number,
            chunk_count=len(chunk_drafts),
        )
        if created_document:
            logger.info("document_created", document_id=document.id, slug=slug)

        return IngestionResult(
            document=document,
            version=version,
            chunk_count=len(chunk_drafts),
            created_document=created_document,
            created_version=True,
            duplicate=False,
        )

    @staticmethod
    def _build_chunk(
        *,
        version_id: int,
        index: int,
        draft: ChunkDraft,
        vector: list[float] | None,
        provider_name: str | None = None,
        model: str | None = None,
    ) -> Chunk:
        """Assemble a chunk row, attaching the embedding when one was produced."""
        now = datetime.now(UTC)
        return Chunk(
            document_version_id=version_id,
            chunk_index=index,
            content=draft.content,
            size_units=draft.size_units,
            size_unit=SIZE_UNIT,
            character_start=draft.character_start,
            character_end=draft.character_end,
            section_title=draft.section_title,
            heading_path=draft.heading_path or None,
            chunk_metadata=draft.metadata,
            embedding=vector,
            # Provenance is written only when a vector exists, so a NULL
            # embedding is never accompanied by a model claim.
            embedding_provider=provider_name if vector is not None else None,
            embedding_model=model if vector is not None else None,
            embedded_at=now if vector is not None else None,
        )

    async def _resolve_document(
        self,
        *,
        title: str,
        slug: str,
        technology: str,
        document_type: DocumentType,
        source_type: SourceType,
        source_uri: str | None,
        metadata: dict[str, Any],
    ) -> tuple[Document, bool]:
        """Find the document by slug, creating it if absent.

        A concurrent creator of the same slug is handled with a SAVEPOINT: the
        INSERT is retried as a lookup instead of surfacing a 500.
        """
        existing = await self.documents.get_by_slug(slug)
        if existing is not None:
            return existing, False

        savepoint = await self.session.begin_nested()
        try:
            created = await self.documents.create(
                Document(
                    title=title,
                    slug=slug,
                    technology=technology,
                    document_type=document_type,
                    source_type=source_type,
                    source_uri=source_uri,
                    status=DocumentStatus.ACTIVE,
                    doc_metadata=metadata,
                )
            )
            await savepoint.commit()
            return created, True
        except IntegrityError:
            await savepoint.rollback()
            raced = await self.documents.get_by_slug(slug)
            if raced is None:  # pragma: no cover - constraint failed for another reason
                raise
            logger.info("document_slug_race_resolved", document_id=raced.id, slug=slug)
            return raced, False
