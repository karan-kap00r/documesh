"""Ingestion job status endpoint.

Read-only view of queued/processed ingestion work. Internal details (payload
content, raw exception text, SQL) are never exposed.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.db.session import session_dependency
from app.ingestion.jobs.schemas import IngestionJobResponse
from app.ingestion.jobs.service import IngestionJobService, to_public

router = APIRouter(prefix="/ingestion-jobs", tags=["ingestion-jobs"])

SessionDep = Annotated[AsyncSession, Depends(session_dependency)]
JobId = Annotated[int, Path(ge=1, description="Ingestion job id")]


@router.get(
    "/{job_id}",
    response_model=IngestionJobResponse,
    summary="Inspect ingestion job status",
)
async def get_ingestion_job(job_id: JobId, session: SessionDep) -> IngestionJobResponse:
    """Return the current state of a job.

    ``status`` is one of ``PENDING``, ``PROCESSING``, ``COMPLETED``, ``FAILED``.
    While a job is ``PENDING`` because of a retry backoff, ``available_at``
    shows when the worker will pick it up again.
    """
    job = await IngestionJobService(session).get(job_id)
    if job is None:
        raise NotFoundError("Ingestion job not found.")
    return to_public(job)
