"""Grounded answer endpoint (Step 9).

Full RAG flow for one query:

    validate → hybrid retrieval → RRF → rerank → context → prompt → LLM → answer

The router is thin: it builds the search service and the RAG answer service from
the request scope, then returns the grounded answer with the context sources that
were supplied to the model. Provider-specific code lives only in the LLM provider.

Transaction safety: retrieval runs against the request's DB session and finishes
*before* generation starts, so no database transaction is held while waiting on the
provider (see ``session_dependency`` teardown after ``search``).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Annotated, cast

import structlog
from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes.search import EmbedderDep, RerankerDep
from app.core.config import get_settings
from app.db.repositories import ChunkRepository
from app.db.session import session_dependency
from app.llm.base import LLMError, LLMProvider
from app.llm.service import LLMService
from app.middleware.rate_limit import limiter
from app.rag.schemas import AnswerResponse, AnswerSource
from app.rag.service import RagAnswerService
from app.search.schemas import SearchRequest
from app.search.service import HYBRID_RERANK, build_search_service

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["query"])

SessionDep = Annotated[AsyncSession, Depends(session_dependency)]


def get_llm_provider(request: Request) -> LLMProvider:
    """Shared LLM provider built at app startup (see ``main.create_app``)."""
    return cast(LLMProvider, request.app.state.llm_provider)


LLMProviderDep = Annotated[LLMProvider, Depends(get_llm_provider)]


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, description="The user's question.")
    top_k: int | None = Field(
        default=None,
        ge=1,
        description="How many final sources to consider. Defaults to SEARCH_DEFAULT_TOP_K.",
    )
    document_ids: list[int] | None = Field(
        default=None,
        description="Optional document-level filter applied to retrieval.",
    )


@router.post(
    "/query",
    response_model=AnswerResponse,
    status_code=status.HTTP_200_OK,
    summary="Answer a question grounded in the indexed documentation",
    responses={
        422: {"description": "Invalid query or parameters"},
        502: {"description": "LLM provider failure"},
    },
)
@limiter.limit(lambda: get_settings().RATE_LIMIT_QUERY)
async def query(
    request: Request,
    payload: QueryRequest,
    session: SessionDep,
    embedder: EmbedderDep,
    reranker: RerankerDep,
    llm_provider: LLMProviderDep,
) -> AnswerResponse:
    """Run the full grounded-answer pipeline and return the answer + sources.

    If retrieval yields no usable context, a deterministic insufficient-context
    answer is returned and the LLM is **not** called. Provider failures surface as
    sanitized application errors (never raw SDK output).
    """
    # --- retrieval + rerank (DB work completes here) -------------------------
    search_service = build_search_service(
        chunks=ChunkRepository(session),
        embedder=embedder,
        mode=HYBRID_RERANK,
        reranker=reranker,
    )
    search_response = await search_service.search(
        SearchRequest(
            query=payload.query,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
            mode=HYBRID_RERANK,
        )
    )

    # --- context → prompt → generation (no DB transaction held) --------------
    rag = RagAnswerService(llm_service=LLMService(llm_provider))
    result = await rag.answer(payload.query, search_response.results)

    usage = None
    if result.usage.total_tokens is not None or result.usage.output_tokens is not None:
        usage = {
            "input_tokens": result.usage.input_tokens,
            "output_tokens": result.usage.output_tokens,
            "total_tokens": result.usage.total_tokens,
        }

    return AnswerResponse(
        answer=result.answer,
        sources=[
            AnswerSource(
                source_id=source.label,
                chunk_id=source.chunk_id,
                document_id=source.document_id,
                document_version_id=source.document_version_id,
                document_title=source.document_title,
                section_title=source.section_title,
                cited=source.label in result.citations.valid,
            )
            for source in result.sources
        ],
        mode=HYBRID_RERANK,
        provider=result.provider,
        model=result.model,
        insufficient_context=result.insufficient_context,
        usage=usage,
        citation_violations=result.citations.fabricated,
        prompt_version=result.prompt_version,
    )


def _sse_event(event: str, data: object) -> str:
    """Format one Server-Sent Event frame.

    ``data`` is JSON-encoded on a single line so embedded newlines in answer text
    can never break framing. The event name lets the client switch on
    ``sources`` / ``token`` / ``citations`` / ``done`` / ``error``.
    """
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


@router.post(
    "/query/stream",
    summary="Stream a grounded answer as Server-Sent Events",
    responses={
        200: {"description": "text/event-stream of sources, tokens, citations, done"},
        422: {"description": "Invalid query or parameters"},
    },
)
@limiter.limit(lambda: get_settings().RATE_LIMIT_QUERY)
async def query_stream(
    request: Request,
    payload: QueryRequest,
    session: SessionDep,
    embedder: EmbedderDep,
    reranker: RerankerDep,
    llm_provider: LLMProviderDep,
) -> StreamingResponse:
    """Run retrieval, then stream the answer token-by-token over SSE.

    Event order:

    * ``sources`` — the context sources supplied to the model (sent *before*
      generation so the client can render provenance immediately);
    * ``token``   — one per text chunk, ``{"text": "..."}``;
    * ``citations`` — validation outcome (``valid`` / ``fabricated`` / ``coverage``);
    * ``done``    — terminal marker with provider/model/usage metadata.

    Any failure after the response has started is reported as a final ``error``
    event (the HTTP status is already 200 at that point), never a raw exception.
    Retrieval completes and its DB work is released **before** streaming begins,
    so no database transaction is held during provider latency.
    """
    settings = get_settings()

    # --- retrieval + rerank (DB work completes here, before streaming) --------
    search_service = build_search_service(
        chunks=ChunkRepository(session),
        embedder=embedder,
        mode=HYBRID_RERANK,
        reranker=reranker,
    )
    search_response = await search_service.search(
        SearchRequest(
            query=payload.query,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
            mode=HYBRID_RERANK,
        )
    )

    rag = RagAnswerService(llm_service=LLMService(llm_provider))
    prepared = rag.prepare_stream(payload.query, search_response.results)
    supplied_labels = [s.label for s in prepared.sources]

    async def event_stream() -> AsyncIterator[str]:
        # Sources first: provenance is available before any token.
        yield _sse_event(
            "sources",
            {
                "sources": [
                    {
                        "source_id": s.label,
                        "chunk_id": s.chunk_id,
                        "document_id": s.document_id,
                        "document_version_id": s.document_version_id,
                        "document_title": s.document_title,
                        "section_title": s.section_title,
                    }
                    for s in prepared.sources
                ],
                "insufficient_context": prepared.insufficient_context,
                "mode": HYBRID_RERANK,
                "prompt_version": prepared.prompt_version,
            },
        )

        # --- insufficient context: emit the deterministic message, no LLM ----
        if prepared.insufficient_context or prepared.token_iter is None:
            text = prepared.fallback_text or settings.LLM_INSUFFICIENT_CONTEXT_MESSAGE
            if text:
                yield _sse_event("token", {"text": text})
            yield _sse_event(
                "citations",
                {"valid": [], "fabricated": [], "coverage": 0.0},
            )
            yield _sse_event(
                "done",
                {
                    "provider": prepared.provider,
                    "model": prepared.model,
                    "insufficient_context": True,
                    "prompt_version": prepared.prompt_version,
                },
            )
            return

        # --- generation: stream tokens, buffering the full text for validation -
        parts: list[str] = []
        emitted = 0
        try:
            async for chunk in prepared.token_iter:
                parts.append(chunk)
                emitted += len(chunk)
                yield _sse_event("token", {"text": chunk})
                # Hard safety cap: stop a runaway completion even if the provider
                # would keep going. The client receives a truncated answer + marker.
                if emitted >= settings.LLM_MAX_STREAM_CHARACTERS:
                    logger.warning(
                        "llm_stream_truncated",
                        max_characters=settings.LLM_MAX_STREAM_CHARACTERS,
                    )
                    break
        except LLMError as exc:
            # Status is already 200; report a sanitized error event. The message is
            # the class default (never provider detail).
            logger.warning(
                "rag_stream_generation_failed",
                error_code=exc.code,
                emitted=emitted,
            )
            yield _sse_event("error", {"code": exc.code, "message": exc.message})
            return

        full_text = "".join(parts)
        citations = rag.finalize_stream(full_text, supplied_labels)
        yield _sse_event(
            "citations",
            {
                "valid": citations.valid,
                "fabricated": citations.fabricated,
                "coverage": citations.coverage,
            },
        )
        yield _sse_event(
            "done",
            {
                "provider": prepared.provider,
                "model": prepared.model,
                "insufficient_context": False,
                "truncated": emitted >= settings.LLM_MAX_STREAM_CHARACTERS,
                "prompt_version": prepared.prompt_version,
            },
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
