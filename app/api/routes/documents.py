"""Document API routes. Thin: validate input, call services, map to schemas.

Routes never normalize, hash, chunk, or manage transactions — those live in
the service layer.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import session_dependency
from app.documents.enums import DocumentStatus, DocumentType
from app.documents.schemas import (
    ChunkItem,
    ChunkListResponse,
    DocumentCreateRequest,
    DocumentDetail,
    DocumentListItem,
    DocumentListResponse,
    DocumentVersionItem,
    VersionSummary,
)
from app.documents.service import DocumentService
from app.ingestion.jobs.schemas import IngestionAcceptedResponse, IngestionPayload
from app.ingestion.jobs.service import IngestionJobService
from app.middleware.rate_limit import limiter

router = APIRouter(prefix="/documents", tags=["documents"])

SessionDep = Annotated[AsyncSession, Depends(session_dependency)]

# Positive integer path id: rejects 0, negatives and non-integers with 422.
DocumentId = Annotated[int, Path(ge=1, description="Document id")]


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestionAcceptedResponse,
    summary="Queue a document for ingestion",
    responses={
        413: {"description": "Document exceeds the configured size limit"},
    },
)
@limiter.limit(lambda: get_settings().RATE_LIMIT_INGESTION)
async def create_document(
    request: Request,
    payload: DocumentCreateRequest,
    session: SessionDep,
) -> IngestionAcceptedResponse:
    """Persist a durable ingestion job and return immediately.

    Since Step 3 this endpoint no longer processes the document inline. It
    validates the request, commits an ``ingestion_jobs`` row and answers
    ``202 Accepted`` with the job id. A separate worker performs the actual
    ingestion; poll ``GET /api/v1/ingestion-jobs/{job_id}`` for progress.
    """
    job_payload = IngestionPayload(
        title=payload.title,
        slug=payload.slug,
        technology=payload.technology,
        document_type=payload.document_type,
        source_type=payload.source_type,
        source_uri=payload.source_uri,
        content_format=payload.content_format,
        content=payload.content,
        metadata=payload.metadata,
    )
    job, created = await IngestionJobService(session).enqueue(job_payload)

    return IngestionAcceptedResponse(
        job_id=job.id,
        status=job.status,
        status_url=f"/api/v1/ingestion-jobs/{job.id}",
        poll_interval_seconds=1,
        created=created,
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    session: SessionDep,
    limit: Annotated[int | None, Query(ge=0)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    technology: str | None = None,
    document_type: DocumentType | None = None,
    document_status: Annotated[DocumentStatus | None, Query(alias="status")] = None,
) -> DocumentListResponse:
    """List documents. ``limit=0`` selects the default page size."""
    max_limit = get_settings().MAX_PAGE_LIMIT
    effective_limit = min(limit or 20, max_limit)

    service = DocumentService(session)
    documents, total = await service.list_documents(
        limit=effective_limit,
        offset=offset,
        technology=technology.strip().lower() if technology else None,
        document_type=document_type,
        status=document_status,
    )
    return DocumentListResponse(
        items=[DocumentListItem.model_validate(d, from_attributes=True) for d in documents],
        total=total,
        limit=effective_limit,
        offset=offset,
    )


@router.get("/{document_id}", response_model=DocumentDetail)
async def get_document(document_id: DocumentId, session: SessionDep) -> DocumentDetail:
    service = DocumentService(session)
    detail = await service.get_detail(document_id)
    document = detail["document"]
    active = detail["active_version"]
    return DocumentDetail(
        id=document.id,
        title=document.title,
        slug=document.slug,
        technology=document.technology,
        document_type=document.document_type,
        source_type=document.source_type,
        source_uri=document.source_uri,
        status=document.status,
        metadata=document.doc_metadata,
        created_at=document.created_at,
        updated_at=document.updated_at,
        version_count=detail["version_count"],
        active_version=VersionSummary(**active) if active else None,
    )


@router.get("/{document_id}/versions", response_model=list[DocumentVersionItem])
async def list_document_versions(
    document_id: DocumentId, session: SessionDep
) -> list[DocumentVersionItem]:
    service = DocumentService(session)
    versions = await service.list_versions(document_id)
    return [
        DocumentVersionItem(
            id=v.id,
            version_number=v.version_number,
            status=v.status.value,
            content_hash=v.content_hash,
            created_at=v.created_at,
            superseded_at=v.superseded_at,
        )
        for v in versions
    ]


@router.get("/{document_id}/chunks", response_model=ChunkListResponse)
async def list_document_chunks(
    document_id: DocumentId,
    session: SessionDep,
    version_number: Annotated[int | None, Query(ge=1)] = None,
    limit: Annotated[int | None, Query(ge=0)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ChunkListResponse:
    """Chunks of the active version by default; pass ``version_number`` for history."""
    max_limit = get_settings().MAX_PAGE_LIMIT
    effective_limit = min(limit or 100, max_limit)

    service = DocumentService(session)
    chunks, total, _ = await service.chunks_for_document(
        document_id,
        version_number=version_number,
        limit=effective_limit,
        offset=offset,
    )
    return ChunkListResponse(
        items=[
            ChunkItem(
                id=c.id,
                chunk_index=c.chunk_index,
                section_title=c.section_title,
                heading_path=c.heading_path,
                content=c.content,
                size_units=c.size_units,
                size_unit=c.size_unit,
                character_start=c.character_start,
                character_end=c.character_end,
            )
            for c in chunks
        ],
        total=total,
        limit=effective_limit,
        offset=offset,
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(document_id: DocumentId, session: SessionDep) -> None:
    """Soft-delete (archive). Idempotent; versions and chunks are preserved."""
    service = DocumentService(session)
    await service.archive(document_id)
