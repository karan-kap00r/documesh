"""Ingestion job application service.

Two responsibilities, kept in one place because they share the retry policy:

* **enqueue** — used by the API. Validates cheaply, writes a durable PENDING
  job and commits. Never touches document data.
* **process_claimed** — used by the worker. Runs the Step 2 ingestion service
  and applies the state machine (complete / retry / fail) based on the outcome.
  It owns no document-processing logic of its own.

Error taxonomy
--------------
``PERMANENT``   deterministic input/domain failure — retrying cannot help.
``TRANSIENT``   infrastructure failure — may succeed later.
``UNEXPECTED``  anything else — retried conservatively, then failed.
"""

from __future__ import annotations

import time
from enum import StrEnum

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import get_settings
from app.core.exceptions import (
    ConflictError,
    DocuMeshError,
    NotFoundError,
    PayloadTooLargeError,
    ValidationError,
)
from app.db.models.document import IngestionJob
from app.db.repositories import IngestionJobRepository
from app.documents.enums import IngestionJobStatus
from app.embeddings.base import (
    EmbeddingPermanentError,
    EmbeddingTransientError,
)
from app.embeddings.service import EmbeddingService
from app.ingestion.jobs.idempotency import idempotency_key
from app.ingestion.jobs.schemas import IngestionJobResponse, IngestionPayload, JobError
from app.ingestion.service import IngestionResult, IngestionService

logger = structlog.get_logger(__name__)


class FailureKind(StrEnum):
    PERMANENT = "PERMANENT"
    TRANSIENT = "TRANSIENT"
    UNEXPECTED = "UNEXPECTED"


#: Exceptions that are deterministic: retrying the same input cannot succeed.
PERMANENT_ERRORS: tuple[type[BaseException], ...] = (
    ValidationError,
    PayloadTooLargeError,
    NotFoundError,
    # Bad credentials, unknown model, malformed request: never retry.
    EmbeddingPermanentError,
)

#: Exceptions that indicate contention/infrastructure — worth retrying.
TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    ConflictError,
    # Timeouts, 429s, 5xx from the embedding provider.
    EmbeddingTransientError,
)


def classify_error(exc: BaseException) -> FailureKind:
    if isinstance(exc, PERMANENT_ERRORS):
        return FailureKind.PERMANENT
    if isinstance(exc, TRANSIENT_ERRORS):
        return FailureKind.TRANSIENT
    if isinstance(exc, DocuMeshError):
        # Unclassified application errors are treated conservatively.
        return FailureKind.UNEXPECTED
    return FailureKind.UNEXPECTED


def backoff_seconds(attempt: int, base: int) -> int:
    """Exponential backoff, capped. ``attempt`` is 1-based."""
    return int(min(base * (2 ** max(0, attempt - 1)), base * 32))


def to_public(job: IngestionJob) -> IngestionJobResponse:
    """Map a job row to its public representation, sanitizing errors."""
    error: JobError | None = None
    if job.status is IngestionJobStatus.FAILED:
        error = JobError(
            code=job.error_code or "INGESTION_FAILED",
            message=job.last_error or "Ingestion failed.",
        )
    return IngestionJobResponse(
        id=job.id,
        status=job.status,
        attempt_count=job.attempt_count,
        max_attempts=job.max_attempts,
        document_id=job.document_id,
        document_version_id=job.document_version_id,
        created_at=job.created_at,
        available_at=job.available_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        failed_at=job.failed_at,
        error=error,
    )


class IngestionJobService:
    """API-side enqueue + worker-side processing orchestration."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.session = session
        self.session_factory = session_factory
        # Built once by the worker at startup and injected here. The API never
        # constructs one: it only enqueues.
        self.embedder = embedder
        self.jobs = IngestionJobRepository(session)

    # ---------------------------------------------------------------- enqueue
    async def enqueue(self, payload: IngestionPayload) -> tuple[IngestionJob, bool]:
        """Persist a durable PENDING job and commit.

        Returns ``(job, created)``. An identical submission (same slug and same
        normalized content) returns the already-queued job with
        ``created=False`` — the request is idempotent and creates no extra work.

        Deduplication is suppressed while the document for this slug is
        ARCHIVED: re-ingesting must reactivate it (Step 2 contract), which
        requires actually running ingestion again.
        """
        settings = get_settings()

        # Cheap, deterministic validation that must fail the HTTP request
        # rather than producing a job that is doomed to fail in the worker.
        size = len(payload.content.encode("utf-8"))
        if size > settings.MAX_DOCUMENT_SIZE_BYTES:
            raise PayloadTooLargeError(
                f"Document content is {size} bytes; "
                f"limit is {settings.MAX_DOCUMENT_SIZE_BYTES}."
            )

        key: str | None = idempotency_key(slug=payload.slug, content=payload.content)
        if await self._is_archived(payload.slug):
            # Force a fresh unit of work so the archived document is reactivated.
            key = None

        job, created = await self.jobs.enqueue(
            payload=payload.model_dump(mode="json"),
            max_attempts=settings.INGESTION_JOB_MAX_ATTEMPTS,
            idempotency_key=key,
        )
        # Commit before acknowledging: a job must be durable when we return.
        await self.session.commit()

        if created:
            logger.info(
                "job_created",
                job_id=job.id,
                slug=payload.slug,
                max_attempts=job.max_attempts,
                content_bytes=size,
            )
        else:
            logger.info(
                "job_deduplicated",
                job_id=job.id,
                slug=payload.slug,
                status=job.status.value,
                attempt_count=job.attempt_count,
            )
        return job, created

    async def _is_archived(self, slug: str) -> bool:
        """True when the document for this slug exists and is archived."""
        from app.db.repositories import DocumentRepository

        document = await DocumentRepository(self.session).get_by_slug(
            slug.strip().lower()
        )
        return document is not None and document.status.value == "ARCHIVED"

    async def get(self, job_id: int) -> IngestionJob | None:
        return await self.jobs.get(job_id)

    # -------------------------------------------------------------- processing
    async def process_claimed(self, job: IngestionJob) -> None:
        """Run ingestion for a claimed job and apply the state machine.

        The job has already been claimed (status=PROCESSING, attempt_count
        incremented) in its own short transaction. Everything here happens in
        *new* transactions so no row lock is held during document processing.
        """
        if self.session_factory is None:
            raise RuntimeError("process_claimed requires a session_factory")

        started = time.perf_counter()

        # Capture scalars FIRST. The ORM instance is bound to a session that gets
        # rolled back on failure; reading attributes afterwards raises
        # PendingRollbackError.
        job_id = job.id
        attempt_count = job.attempt_count
        max_attempts = job.max_attempts
        payload = IngestionPayload.model_validate(job.payload)

        logger.info(
            "job_started",
            job_id=job_id,
            attempt_count=attempt_count,
            max_attempts=max_attempts,
        )

        try:
            async with self.session_factory() as session:
                service = IngestionService(session, embedder=self.embedder)
                result = await service.ingest(
                    title=payload.title,
                    slug=payload.slug,
                    technology=payload.technology,
                    document_type=payload.document_type,
                    source_type=payload.source_type,
                    source_uri=payload.source_uri,
                    content_format=payload.content_format,
                    content=payload.content,
                    metadata=payload.metadata,
                    # Bind to THIS session: the job UPDATE must be part of the
                    # same transaction as the document INSERT it references.
                    on_result=lambda r: self._link_result(session, job_id, r),
                )
        except Exception as exc:  # noqa: BLE001 - classified below, never swallowed
            await self._handle_failure(job_id, exc)
            return

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "job_completed",
            job_id=job_id,
            document_id=result.document.id,
            document_version_id=result.version.id if result.version else None,
            attempt_count=attempt_count,
            max_attempts=max_attempts,
            duplicate=result.duplicate,
            chunk_count=result.chunk_count,
            duration_ms=duration_ms,
        )

    async def _link_result(
        self, session: AsyncSession, job_id: int, result: IngestionResult
    ) -> None:
        """Called inside the ingestion transaction: stamp ids onto the job.

        ``session`` is the ingestion session (not ``self.session``): the job row
        must be updated in the same transaction as the document/version rows,
        otherwise the foreign key is violated. Flushing first forces the
        document INSERT to reach the database before the job UPDATE references
        it.
        """
        await session.flush()

        jobs = IngestionJobRepository(session)
        job = await jobs.get(job_id)
        if job is None:  # pragma: no cover - job cannot vanish mid-flight
            return
        await jobs.mark_completed(
            job,
            document_id=result.document.id,
            document_version_id=result.version.id if result.version else None,
        )

    async def _handle_failure(self, job_id: int, exc: BaseException) -> None:
        """Record the outcome of a failed attempt in a fresh transaction."""
        if self.session_factory is None:  # pragma: no cover
            return

        kind = classify_error(exc)
        settings = get_settings()

        async with self.session_factory() as session:
            jobs = IngestionJobRepository(session)
            job = await jobs.get(job_id)
            if job is None:  # pragma: no cover
                return

            code = type(exc).__name__
            public_message = _public_message(exc, kind)

            # Permanent failures never retry, regardless of remaining attempts.
            exhausted = (
                kind is FailureKind.PERMANENT
                or job.attempt_count >= job.max_attempts
            )

            if exhausted:
                await jobs.mark_failed(
                    job, error_code=code, error=public_message
                )
                await session.commit()
                logger.error(
                    "job_failed",
                    job_id=job_id,
                    attempt_count=job.attempt_count,
                    max_attempts=job.max_attempts,
                    failure_kind=kind.value,
                    error_code=code,
                )
                return

            delay = backoff_seconds(job.attempt_count, settings.INGESTION_JOB_RETRY_BASE_SECONDS)
            await jobs.schedule_retry(
                job, delay_seconds=delay, error_code=code, error=public_message
            )
            await session.commit()
            logger.warning(
                "job_retry_scheduled",
                job_id=job_id,
                attempt_count=job.attempt_count,
                max_attempts=job.max_attempts,
                retry_in_seconds=delay,
                failure_kind=kind.value,
                error_code=code,
            )


def _public_message(exc: BaseException, kind: FailureKind) -> str:
    """Never leak SQL, stack traces or driver internals to clients."""
    if isinstance(exc, DocuMeshError):
        return exc.message
    if kind is FailureKind.PERMANENT:
        return "Ingestion rejected the document."
    return "Ingestion failed due to a temporary internal error; it will be retried."
