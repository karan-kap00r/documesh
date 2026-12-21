"""Internal RAG context endpoint (Step 8).

Exposes the retrieval → context → prompt pipeline for inspection and manual
testing **without any LLM call**. It returns the assembled context and the
provider-neutral prompt so an engineer can verify budgeting, dedup, source labels
and injection safety before generation is built.

Deliberately internal: mounted only when ``APP_ENV != production`` (see
``app.api.router``). Full prompts are not production-default behaviour.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes.search import EmbedderDep, RerankerDep
from app.db.repositories import ChunkRepository
from app.db.session import session_dependency
from app.rag.schemas import AssembledContext, PromptPayload
from app.rag.service import RagContextService
from app.search.schemas import SearchRequest, SearchResultItem
from app.search.service import HYBRID_RERANK, build_search_service

router = APIRouter(prefix="/rag", tags=["rag"])

SessionDep = Annotated[AsyncSession, Depends(session_dependency)]


class RagContextRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str
    top_k: int | None = None
    document_ids: list[int] | None = None


class RagContextResponse(BaseModel):
    query: str
    sources: list[SearchResultItem]
    context: AssembledContext
    prompt: PromptPayload


@router.post(
    "/context",
    response_model=RagContextResponse,
    summary="(internal) Inspect assembled context + prompt for a query",
)
async def build_context(
    payload: RagContextRequest,
    session: SessionDep,
    embedder: EmbedderDep,
    reranker: RerankerDep,
) -> RagContextResponse:
    """Run hybrid_rerank retrieval, then assemble bounded context and a prompt.

    No LLM is called. Useful to verify Step 8 behaviour end-to-end.
    """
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

    rag = RagContextService()
    built = rag.build(payload.query, search_response.results)

    return RagContextResponse(
        query=payload.query,
        sources=search_response.results,
        context=built.context,
        prompt=built.prompt,
    )
