"""Search endpoint (Steps 5–7).

Thin by design: validate the request body, build the service from the request
scope (session + shared embedder + shared reranker) and return its result. All
retrieval, fusion and reranking logic lives in :mod:`app.search.service` and
:mod:`app.search.reranking`.
"""

from __future__ import annotations

from typing import Annotated, cast

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.repositories import ChunkRepository
from app.db.session import session_dependency
from app.embeddings.service import EmbeddingService
from app.middleware.rate_limit import limiter
from app.rerankers.base import Reranker
from app.search.schemas import SearchRequest, SearchResponse
from app.search.service import build_search_service

router = APIRouter(prefix="/search", tags=["search"])

SessionDep = Annotated[AsyncSession, Depends(session_dependency)]


def get_embedder(request: Request) -> EmbeddingService:
    """Shared embedding service built at app startup (see ``main.create_app``)."""
    # app.state is untyped; the concrete value is set in the lifespan.
    return cast(EmbeddingService, request.app.state.embedder)


EmbedderDep = Annotated[EmbeddingService, Depends(get_embedder)]


def get_reranker(request: Request) -> Reranker:
    """Shared reranker built at app startup (see ``main.create_app``)."""
    return cast(Reranker, request.app.state.reranker)


RerankerDep = Annotated[Reranker, Depends(get_reranker)]


@router.post(
    "",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Hybrid search over chunk embeddings",
    responses={
        422: {"description": "Invalid query, top_k out of bounds, or bad payload"},
        500: {"description": "Embedding/reranker provider or database failure"},
    },
)
@limiter.limit(lambda: get_settings().RATE_LIMIT_SEARCH)
async def search(
    request: Request,
    payload: SearchRequest,
    session: SessionDep,
    embedder: EmbedderDep,
    reranker: RerankerDep,
) -> SearchResponse:
    """Return the ``top_k`` best chunks for ``query`` under the chosen ``mode``.

    * ``hybrid`` (default) — RRF fusion of semantic (pgvector) and lexical
      (PostgreSQL full-text) candidates; ``score`` is the fusion score and
      ``semantic_rank``/``lexical_rank`` show each retriever's contribution.
    * ``hybrid_rerank`` — hybrid retrieval, then a cross-encoder reranker rescores
      the candidate set; ``score`` is the reranker score, ``rrf_score`` carries the
      pre-rerank fusion score, ``fallback_used`` flags RRF-only degradation.
    * ``semantic`` — pgvector cosine similarity only; ``score`` in ``[-1, 1]``.
    * ``lexical`` — PostgreSQL full-text only; ``score`` is ``ts_rank_cd``.

    Only searchable content is returned (archived documents and obsolete
    versions are excluded in every mode). A query with no eligible matches
    returns ``{"results": []}`` with HTTP 200.
    """
    service = build_search_service(
        chunks=ChunkRepository(session),
        embedder=embedder,
        mode=payload.mode,
        reranker=reranker,
    )
    # Errors (ValidationError, EmbeddingError, DB failures) propagate to the
    # global handlers, which map them to safe status codes and never leak SQL or
    # stack traces.
    return await service.search(payload)
