"""Search services (Steps 5–7): semantic, lexical, hybrid and hybrid+rerank.

Layering — routers stay thin::

    Router → HybridSearchService
               ├─→ SemanticRetriever → EmbeddingService → EmbeddingProvider
               │                     ↘ ChunkRepository.search_by_embedding → pgvector
               ├─→ LexicalRetriever   → ChunkRepository.search_lexical    → PostgreSQL FTS
               └─→ reciprocal_rank_fusion (pure, app/search/fusion.py)

Design
------
* Each retriever independently produces a **ranked candidate list** and knows
  nothing about fusion. ``SemanticRetriever`` is the Step 5 logic verbatim;
  ``LexicalRetriever`` is the new FTS path.
* ``HybridSearchService`` runs both, adapts their lists into ``RankedItem``s,
  fuses them with RRF, and trims to ``top_k`` — no score averaging, no duplicate
  rows (fusion merges by ``chunk_id``).
* Visibility filtering lives in the repository (``_eligible_chunks_stmt``) and is
  therefore identical for both retrievers; ``document_ids`` is passed to both.
* Only the semantic path embeds the query, and it does so exactly once per
  request.

Failure policy (explicit, no silent degradation)
------------------------------------------------
If query embedding or a retriever fails, the error propagates and the request
returns a 5xx — we never return a half-hybrid result pretending both ran.
Reranker failures (Step 7) are classified: permanent errors surface immediately;
transient ones get one retry, then optionally fall back to RRF (logged, and
flagged via ``fallback_used``).
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import structlog

from app.core.config import get_settings
from app.core.exceptions import DocuMeshError, ValidationError
from app.db.repositories import ChunkMatch, ChunkRepository
from app.embeddings.service import EmbeddingService
from app.rerankers.base import Reranker
from app.search.fusion import FusedItem, RankedItem, reciprocal_rank_fusion
from app.search.reranking import RerankingService
from app.search.schemas import SearchMode, SearchRequest, SearchResponse, SearchResultItem

logger = structlog.get_logger(__name__)

SEMANTIC: SearchMode = "semantic"
LEXICAL: SearchMode = "lexical"
HYBRID: SearchMode = "hybrid"
HYBRID_RERANK: SearchMode = "hybrid_rerank"


# --------------------------------------------------------------- validation
class _SearchBase:
    """Shared request validation and result shaping for all strategies."""

    def __init__(self, *, chunks: ChunkRepository) -> None:
        self.chunks = chunks

    async def search(self, request: SearchRequest) -> SearchResponse:
        """Execute a search. Implemented by each concrete strategy."""
        raise NotImplementedError

    def _validate(self, request: SearchRequest) -> tuple[str, int]:
        settings = get_settings()
        query = request.query.strip()
        if not query:
            raise ValidationError("query must not be empty.")
        if len(query) > settings.SEARCH_MAX_QUERY_LENGTH:
            raise ValidationError(
                f"query must be at most {settings.SEARCH_MAX_QUERY_LENGTH} characters."
            )
        top_k = request.resolved_top_k()
        if top_k < 1 or top_k > settings.SEARCH_MAX_TOP_K:
            raise ValidationError(
                f"top_k must be between 1 and {settings.SEARCH_MAX_TOP_K}."
            )
        return query, top_k

    @staticmethod
    def _item(match: ChunkMatch, *, mode: SearchMode, score: float) -> SearchResultItem:
        return SearchResultItem(
            chunk_id=match.chunk.id,
            document_id=match.document_id,
            document_version_id=match.chunk.document_version_id,
            content=match.chunk.content,
            mode=mode,
            score=score,
        )


# --------------------------------------------------------------- retrievers
class SemanticRetriever(_SearchBase):
    """pgvector cosine retrieval (Step 5)."""

    def __init__(self, *, chunks: ChunkRepository, embedder: EmbeddingService) -> None:
        super().__init__(chunks=chunks)
        self.embedder = embedder

    async def retrieve(
        self,
        query: str,
        *,
        limit: int,
        document_ids: list[int] | None,
    ) -> list[ChunkMatch]:
        """Return up to ``limit`` matches with raw cosine ``score`` (higher = closer).

        The query is embedded **once** here. A provider failure propagates as a
        :class:`DocuMeshError` — the caller surfaces it, never masks it.
        """
        vectors = await self.embedder.embed_texts([query])
        # EmbeddingService validates dimension/count, so this is defensive only.
        if len(vectors) != 1 or len(vectors[0]) != self.embedder.dimension:
            raise ValidationError("Query embedding has an unexpected shape.")

        return await self.chunks.search_by_embedding(
            vectors[0],
            limit=limit,
            embedding_model=self.embedder.model,
            embedding_provider=self.embedder.provider_name,
            document_ids=document_ids,
        )


class LexicalRetriever(_SearchBase):
    """PostgreSQL full-text retrieval against the stored ``search_vector``."""

    async def retrieve(
        self,
        query: str,
        *,
        limit: int,
        document_ids: list[int] | None,
    ) -> list[ChunkMatch]:
        return await self.chunks.search_lexical(
            query,
            limit=limit,
            document_ids=document_ids,
        )


# ------------------------------------------------------------------ services
class SemanticSearchService(_SearchBase):
    """Semantic-only search (Step 5 contract preserved)."""

    def __init__(self, *, chunks: ChunkRepository, embedder: EmbeddingService) -> None:
        super().__init__(chunks=chunks)
        self._retriever = SemanticRetriever(chunks=chunks, embedder=embedder)

    async def search(self, request: SearchRequest) -> SearchResponse:
        query, top_k = self._validate(request)
        started = time.perf_counter()
        logger.info(
            "search_started",
            search_mode=SEMANTIC,
            query_length=len(query),
            top_k=top_k,
            document_filter_count=len(request.document_ids or []),
        )

        matches = await self._retriever.retrieve(
            query, limit=top_k, document_ids=request.document_ids
        )

        # Repository ``score`` is ``-cosine_distance`` (higher = better). Convert
        # back to the Step 5 public contract: cosine similarity = 1 - distance.
        results = [
            self._item(m, mode=SEMANTIC, score=round(1.0 + m.score, 6))
            for m in matches
        ]
        logger.info(
            "search_completed",
            search_mode=SEMANTIC,
            top_k=top_k,
            result_count=len(results),
            search_latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return SearchResponse(query=request.query, mode=SEMANTIC, results=results)


class LexicalSearchService(_SearchBase):
    """Lexical-only search (no embedding required)."""

    def __init__(self, *, chunks: ChunkRepository) -> None:
        super().__init__(chunks=chunks)
        self._retriever = LexicalRetriever(chunks=chunks)

    async def search(self, request: SearchRequest) -> SearchResponse:
        query, top_k = self._validate(request)
        started = time.perf_counter()
        logger.info(
            "search_started",
            search_mode=LEXICAL,
            query_length=len(query),
            top_k=top_k,
            document_filter_count=len(request.document_ids or []),
        )

        matches = await self._retriever.retrieve(
            query, limit=top_k, document_ids=request.document_ids
        )

        results = [
            # Raw ts_rank_cd is meaningful only within this response; report it
            # as the lexical score so callers can order/inspect it.
            self._item(m, mode=LEXICAL, score=round(m.score, 6))
            for m in matches
        ]
        logger.info(
            "search_completed",
            search_mode=LEXICAL,
            top_k=top_k,
            result_count=len(results),
            search_latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return SearchResponse(query=request.query, mode=LEXICAL, results=results)


class HybridSearchService(_SearchBase):
    """Semantic + lexical retrieval fused with Reciprocal Rank Fusion."""

    def __init__(
        self,
        *,
        chunks: ChunkRepository,
        embedder: EmbeddingService,
        semantic: SemanticRetriever | None = None,
        lexical: LexicalRetriever | None = None,
    ) -> None:
        super().__init__(chunks=chunks)
        self.semantic = semantic or SemanticRetriever(chunks=chunks, embedder=embedder)
        self.lexical = lexical or LexicalRetriever(chunks=chunks)

    async def _retrieve_and_fuse(
        self,
        query: str,
        *,
        document_ids: list[int] | None,
        candidate_limit: int,
        fuse_limit: int,
    ) -> tuple[list[FusedItem], int, int]:
        """Retrieve both lists, fuse with RRF, and return (fused, n_sem, n_lex).

        Shared by ``hybrid`` and ``hybrid_rerank`` so the retrieval/fusion logic
        exists exactly once. ``fuse_limit`` is how many fused candidates are kept
        for the caller: ``top_k`` for plain hybrid, or the (larger) rerank
        candidate count for reranked hybrid.
        """
        settings = get_settings()
        try:
            semantic_matches = await self.semantic.retrieve(
                query, limit=candidate_limit, document_ids=document_ids
            )
        except DocuMeshError as exc:
            logger.warning(
                "hybrid_semantic_failed",
                error_code=type(exc).__name__,
                query_length=len(query),
                candidate_limit=candidate_limit,
            )
            # Explicit failure — never a silent half-hybrid result.
            raise

        lexical_matches = await self.lexical.retrieve(
            query, limit=candidate_limit, document_ids=document_ids
        )

        fused = reciprocal_rank_fusion(
            [
                _as_ranked(semantic_matches, SEMANTIC),
                _as_ranked(lexical_matches, LEXICAL),
            ],
            k=settings.RRF_K,
            limit=fuse_limit,
        )
        return fused, len(semantic_matches), len(lexical_matches)

    async def search(self, request: SearchRequest) -> SearchResponse:
        settings = get_settings()
        query, top_k = self._validate(request)

        # Expanded candidate depth: fusion must see enough per-list context that
        # a chunk doing well in BOTH lists can overtake a single-list #1.
        candidate_limit = top_k * settings.HYBRID_CANDIDATE_MULTIPLIER
        started = time.perf_counter()
        logger.info(
            "search_started",
            search_mode=HYBRID,
            query_length=len(query),
            top_k=top_k,
            candidate_limit=candidate_limit,
            rrf_k=settings.RRF_K,
            document_filter_count=len(request.document_ids or []),
        )

        fused, n_sem, n_lex = await self._retrieve_and_fuse(
            query,
            document_ids=request.document_ids,
            candidate_limit=candidate_limit,
            fuse_limit=top_k,
        )

        results = [self._fused_item(item) for item in fused]

        logger.info(
            "search_completed",
            search_mode=HYBRID,
            top_k=top_k,
            semantic_candidate_count=n_sem,
            lexical_candidate_count=n_lex,
            fused_result_count=len(results),
            rrf_k=settings.RRF_K,
            search_latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return SearchResponse(query=request.query, mode=HYBRID, results=results)

    def _fused_item(self, item: FusedItem) -> SearchResultItem:
        match: ChunkMatch = item.payload  # type: ignore[assignment]
        return SearchResultItem(
            chunk_id=match.chunk.id,
            document_id=match.document_id,
            document_version_id=match.chunk.document_version_id,
            content=match.chunk.content,
            mode=HYBRID,
            # Fusion score, NOT cosine — clearly distinct semantics.
            score=round(item.score, 6),
            semantic_rank=item.ranks.get(SEMANTIC),
            lexical_rank=item.ranks.get(LEXICAL),
        )


class HybridRerankSearchService(HybridSearchService):
    """Hybrid retrieval → RRF → cross-encoder reranker → final top-K (Step 7).

    Candidate strategy: retrieval+fusion produce up to ``RERANK_CANDIDATE_LIMIT``
    fused candidates (never more than ``top_k`` and never fewer than needed), the
    reranker rescores exactly those, and the final ``top_k`` is the head of the
    reranker ordering. The reranker never introduces new chunks, so every
    candidate it scores was already visibility-filtered by retrieval.
    """

    def __init__(
        self,
        *,
        chunks: ChunkRepository,
        embedder: EmbeddingService,
        reranker: Reranker,
        semantic: SemanticRetriever | None = None,
        lexical: LexicalRetriever | None = None,
        reranking_service: RerankingService | None = None,
    ) -> None:
        super().__init__(
            chunks=chunks, embedder=embedder, semantic=semantic, lexical=lexical
        )
        self.reranking = reranking_service or RerankingService(reranker)

    async def search(self, request: SearchRequest) -> SearchResponse:
        settings = get_settings()
        query, top_k = self._validate(request)

        # Rerank candidate depth is bounded by the configured limit, but never
        # smaller than top_k and never larger than the per-retriever expansion.
        candidate_limit = top_k * settings.HYBRID_CANDIDATE_MULTIPLIER
        rerank_limit = max(top_k, min(settings.RERANK_CANDIDATE_LIMIT, candidate_limit))

        started = time.perf_counter()
        logger.info(
            "search_started",
            search_mode=HYBRID_RERANK,
            query_length=len(query),
            top_k=top_k,
            candidate_limit=candidate_limit,
            rerank_candidate_limit=rerank_limit,
            rrf_k=settings.RRF_K,
            rerank_provider=self.reranking.reranker.name,
            rerank_model=self.reranking.reranker.model,
            document_filter_count=len(request.document_ids or []),
        )

        fused, n_sem, n_lex = await self._retrieve_and_fuse(
            query,
            document_ids=request.document_ids,
            candidate_limit=candidate_limit,
            fuse_limit=rerank_limit,
        )

        if not fused:
            logger.info(
                "search_completed",
                search_mode=HYBRID_RERANK,
                top_k=top_k,
                candidate_count=0,
                result_count=0,
                fallback_used=False,
                search_latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            return SearchResponse(
                query=request.query, mode=HYBRID_RERANK, results=[], fallback_used=False
            )

        documents = [_payload_match(item).chunk.content for item in fused]
        rerank = await self.reranking.rerank(query, documents)

        # Attach each score to its chunk by POSITION (the service guarantees the
        # scores are aligned to the documents we passed, in this same order).
        scored = list(zip(fused, rerank.scores, strict=True))
        if not rerank.fallback_used:
            # Primary ordering = reranker score. Stable tie-break keeps the RRF
            # order (which is already deterministic) among equal scores.
            scored.sort(key=lambda pair: -pair[1])

        results = [
            self._rerank_item(item, score, fallback_used=rerank.fallback_used)
            for item, score in scored[:top_k]
        ]

        logger.info(
            "search_completed",
            search_mode=HYBRID_RERANK,
            top_k=top_k,
            candidate_count=len(fused),
            semantic_candidate_count=n_sem,
            lexical_candidate_count=n_lex,
            rerank_provider=rerank.rerank_provider,
            rerank_model=rerank.rerank_model,
            rerank_latency_ms=rerank.latency_ms,
            fallback_used=rerank.fallback_used,
            result_count=len(results),
            search_latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        return SearchResponse(
            query=request.query,
            mode=HYBRID_RERANK,
            results=results,
            fallback_used=rerank.fallback_used,
        )

    def _rerank_item(
        self, item: FusedItem, score: float, *, fallback_used: bool
    ) -> SearchResultItem:
        match = _payload_match(item)
        return SearchResultItem(
            chunk_id=match.chunk.id,
            document_id=match.document_id,
            document_version_id=match.chunk.document_version_id,
            content=match.chunk.content,
            mode=HYBRID_RERANK,
            # Public score = reranker score. On fallback it is 0.0 (the RRF order
            # is preserved; score is explicitly meaningless in that case).
            score=round(score, 6),
            semantic_rank=item.ranks.get(SEMANTIC),
            lexical_rank=item.ranks.get(LEXICAL),
            rrf_score=round(item.score, 6),
            fallback_used=fallback_used,
            document_title=match.document_title,
            document_source_uri=match.document_source_uri,
            section_title=match.chunk.section_title,
            heading_path=match.chunk.heading_path,
            chunk_index=match.chunk.chunk_index,
        )


def _payload_match(item: FusedItem) -> ChunkMatch:
    return item.payload  # type: ignore[return-value]


def _as_ranked(matches: Sequence[ChunkMatch], retriever: str) -> list[RankedItem]:
    return [
        RankedItem(chunk_id=m.chunk.id, retriever=retriever, payload=m) for m in matches
    ]


def build_search_service(
    *,
    chunks: ChunkRepository,
    embedder: EmbeddingService,
    mode: str,
    reranker: Reranker | None = None,
) -> _SearchBase:
    """Factory the router uses to pick the strategy for ``mode``."""
    if mode == SEMANTIC:
        return SemanticSearchService(chunks=chunks, embedder=embedder)
    if mode == LEXICAL:
        return LexicalSearchService(chunks=chunks)
    if mode == HYBRID_RERANK:
        if reranker is None:
            raise ValidationError(
                "hybrid_rerank mode requires a configured reranker."
            )
        return HybridRerankSearchService(
            chunks=chunks, embedder=embedder, reranker=reranker
        )
    return HybridSearchService(chunks=chunks, embedder=embedder)


#: Backwards-compatible alias: Step 5's service was semantic-only. Existing
#: callers importing ``SearchService`` keep working and get semantic behaviour.
SearchService = SemanticSearchService
