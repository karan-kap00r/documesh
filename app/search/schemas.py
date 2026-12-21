"""Pydantic schemas for search (Steps 5–6).

Score semantics depend on the requested ``mode``:

**semantic** (Step 5) — pgvector cosine *distance* is converted once to a
similarity score::

    score = 1 - cosine_distance        # range [-1, 1], higher is better

**hybrid** (Step 6) — Reciprocal Rank Fusion combines semantic and lexical
ranks. The public ``score`` is the **RRF fusion score** (::

    score = Σ 1 / (RRF_K + rank_i)

), a small positive number whose meaning is relative ranking, *not* cosine
similarity. It must never be interpreted on the cosine scale. Per-retriever
``semantic_rank`` / ``lexical_rank`` (1-based; ``None`` when absent) make the
fusion transparent.

In **hybrid** / **hybrid_rerank** modes a chunk appears at most once and results
are ordered best-first.

**hybrid_rerank** (Step 7) — hybrid candidates are rescored by a cross-encoder
reranker. The public ``score`` is the **reranker score** (provider-specific scale,
higher = better), and ``rrf_score`` carries the pre-rerank fusion score for
debugging. ``fallback_used`` is true when the reranker was unavailable and the
ordering is the plain RRF order.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.core.config import get_settings

SearchMode = Literal["semantic", "lexical", "hybrid", "hybrid_rerank"]

#: Non-blank, whitespace-trimmed query text. Length is bounded at runtime from
#: settings (``SEARCH_MAX_QUERY_LENGTH``) rather than at import, so changing the
#: limit needs no code change and the test suite can tighten it per test.
NonBlankQuery = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: NonBlankQuery = Field(
        description="Natural-language query. Must not be empty or whitespace-only.",
        examples=["How does authentication work?"],
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Maximum number of results. Omit to use SEARCH_DEFAULT_TOP_K. "
            "Values below 1 or above SEARCH_MAX_TOP_K are rejected."
        ),
        examples=[5],
    )
    mode: SearchMode = Field(
        default="hybrid",
        description=(
            "Retrieval strategy. 'hybrid' fuses semantic + lexical with RRF "
            "(default); 'hybrid_rerank' additionally rescoring candidates with a "
            "cross-encoder reranker; 'semantic' uses pgvector cosine similarity "
            "only; 'lexical' uses PostgreSQL full-text search only."
        ),
        examples=["hybrid"],
    )
    document_ids: list[int] | None = Field(
        default=None,
        description=(
            "Optional document-level filter. When present, only chunks from "
            "these documents are considered. An empty list matches no "
            "documents and therefore returns no results."
        ),
        examples=[[1, 2]],
    )

    def resolved_top_k(self) -> int:
        """Concrete top_k after applying the default. Bounds re-checked in service."""
        settings = get_settings()
        return self.top_k if self.top_k is not None else settings.SEARCH_DEFAULT_TOP_K


class SearchResultItem(BaseModel):
    chunk_id: int
    document_id: int
    document_version_id: int
    content: str
    #: Retrieval strategy that produced this response row set.
    mode: SearchMode = "semantic"
    score: float = Field(
        description=(
            "Relevance score. 'semantic' → cosine similarity in [-1, 1]; "
            "'hybrid' → RRF fusion score; 'lexical' → ts_rank_cd; "
            "'hybrid_rerank' → the reranker's relevance score. Only meaningful "
            "relative to the other results in the same response."
        ),
    )
    #: 1-based rank in the semantic candidate list, or null if not present there.
    semantic_rank: int | None = None
    #: 1-based rank in the lexical candidate list, or null if not present there.
    lexical_rank: int | None = None
    #: Pre-rerank RRF fusion score (hybrid_rerank mode only). Debug metadata.
    rrf_score: float | None = Field(
        default=None,
        description="RRF fusion score before reranking (hybrid_rerank only).",
    )
    #: True when the reranker was unavailable and RRF ordering was returned.
    fallback_used: bool = False
    #: Provenance for context assembly / citations (Step 8). Optional: only the
    #: rerank path populates these; they are safe, non-sensitive metadata.
    document_title: str | None = None
    document_source_uri: str | None = None
    section_title: str | None = None
    heading_path: list[str] | None = None
    chunk_index: int | None = None


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    results: list[SearchResultItem]
    #: True when the response is a documented fallback (e.g. RRF ordering because
    #: the reranker was unavailable). Lets clients distinguish degraded answers.
    fallback_used: bool = False
