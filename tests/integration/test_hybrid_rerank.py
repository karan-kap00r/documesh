"""Hybrid + rerank integration tests (Step 7).

Full pipeline against real PostgreSQL + pgvector + FTS:

    semantic + lexical → RRF → reranker → final top-K

Embeddings use the configured provider; reranking uses the deterministic fake
reranker (no network). The fake scores by query-term overlap and honours a
``[rerank:X]`` marker in chunk text, which lets tests construct an exact,
predictable rerank ordering that differs from the RRF ordering.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import select

from app.core.config import get_settings
from app.db.models.document import Chunk, Document, DocumentVersion
from app.db.repositories import ChunkRepository
from app.documents.enums import DocumentStatus, IngestionJobStatus, VersionStatus
from app.embeddings.factory import create_embedding_provider
from app.embeddings.service import EmbeddingService
from app.ingestion.jobs.schemas import IngestionPayload
from app.ingestion.jobs.service import IngestionJobService
from app.rerankers.base import RerankTransientError
from app.rerankers.fake import DeterministicFakeReranker
from app.search.reranking import RerankingService
from app.search.schemas import SearchRequest
from app.search.service import HybridRerankSearchService, HybridSearchService
from app.workers.ingestion import IngestionWorker
from tests.conftest import document_payload

pytestmark = pytest.mark.asyncio

DIMENSION = get_settings().EMBEDDING_DIMENSION
_CONFIGURED = create_embedding_provider(get_settings())
CONFIGURED_MODEL = _CONFIGURED.model
CONFIGURED_PROVIDER = _CONFIGURED.name


def _embedder() -> EmbeddingService:
    return EmbeddingService(
        create_embedding_provider(get_settings()),
        batch_size=get_settings().EMBEDDING_BATCH_SIZE,
    )


async def _hybrid_rerank(sf, query: str, *, top_k=None, reranker=None, document_ids=None):
    async with sf() as session:
        rr = reranker or DeterministicFakeReranker()
        service = HybridRerankSearchService(
            chunks=ChunkRepository(session),
            embedder=_embedder(),
            reranker=rr,
            reranking_service=RerankingService(rr, fallback_to_rrf=True),
        )
        return await service.search(
            SearchRequest(
                query=query, top_k=top_k, document_ids=document_ids, mode="hybrid_rerank"
            )
        )


async def _hybrid(sf, query: str, *, top_k=None):
    async with sf() as session:
        service = HybridSearchService(
            chunks=ChunkRepository(session), embedder=_embedder()
        )
        return await service.search(SearchRequest(query=query, top_k=top_k, mode="hybrid"))


async def _ingest(sf, **overrides: object) -> int:
    async with sf() as session:
        job, _ = await IngestionJobService(session).enqueue(
            IngestionPayload.model_validate(document_payload(**overrides))
        )
        job_id = job.id
    worker = IngestionWorker(
        sf, poll_interval=0.01, processing_timeout=60, recovery_interval=0.0,
        embedder=_embedder(),
    )
    for _ in range(50):
        async with sf() as session:
            from app.db.models.document import IngestionJob

            current = await session.get(IngestionJob, job_id)
            if current is not None and current.status in (
                IngestionJobStatus.COMPLETED,
                IngestionJobStatus.FAILED,
            ):
                break
        claimed = await worker._claim_one()
        if claimed is not None:
            await worker._process(claimed[0])
    async with sf() as session:
        from app.db.models.document import IngestionJob

        job = await session.get(IngestionJob, job_id)
        assert job is not None and job.document_version_id is not None, job
        return job.document_version_id


def _basis(index: int) -> list[float]:
    vec = [0.0] * DIMENSION
    vec[index] = 1.0
    return vec


async def _manual_corpus(sf, *, contents: list[str], vectors: list[list[float]]):
    """Insert an ACTIVE doc/version with explicit content + vectors; return ids."""
    assert len(contents) == len(vectors)
    async with sf() as session:
        doc = Document(
            title="Manual", slug="manual-rerank", technology="test",
            document_type="DOCUMENTATION", source_type="MANUAL",
            status=DocumentStatus.ACTIVE,
        )
        session.add(doc)
        await session.flush()
        version = DocumentVersion(
            document_id=doc.id, version_number=1, content_hash="0" * 64,
            raw_content="x", normalized_content="x", status=VersionStatus.ACTIVE,
        )
        session.add(version)
        await session.flush()
        ids = []
        for index, (text, vec) in enumerate(zip(contents, vectors, strict=True)):
            chunk = Chunk(
                document_version_id=version.id, chunk_index=index, content=text,
                size_units=len(text), size_unit="characters", chunk_metadata={},
                embedding=vec, embedding_provider=CONFIGURED_PROVIDER,
                embedding_model=CONFIGURED_MODEL, embedded_at=datetime.now(UTC),
            )
            session.add(chunk)
            await session.flush()
            ids.append(chunk.id)
        await session.commit()
        return ids


# --------------------------------------------------------------- pipeline basics
async def test_hybrid_rerank_returns_final_results_with_scores(test_session_factory) -> None:
    await _ingest(
        test_session_factory,
        slug="jwt",
        content="# JWT\n\nJWT token validation authenticates requests.\n",
    )
    response = await _hybrid_rerank(test_session_factory, "JWT token validation", top_k=5)

    assert response.mode == "hybrid_rerank"
    assert response.results
    assert response.fallback_used is False
    for item in response.results:
        assert item.mode == "hybrid_rerank"
        # rerank score present; rrf_score carries the debug metadata
        assert item.rrf_score is not None
        assert 0.0 <= item.score <= 1.0


async def test_rerank_ordering_follows_reranker_scores(test_session_factory) -> None:
    """A chunk that RRF ranks low but the reranker prefers must move to the top.

    The ``[rerank:X]`` markers make the reranker scores explicit and independent
    of the heuristic, so the final order is exactly by X descending.
    """
    ids = await _manual_corpus(
        test_session_factory,
        contents=[
            "alpha beta gamma [rerank:0.10]",   # RRF likely high (lexical), low rerank
            "delta epsilon [rerank:0.95]",      # low RRF, highest rerank
            "zeta eta theta [rerank:0.50]",     # middle
        ],
        vectors=[_basis(0), _basis(1), _basis(2)],
    )
    a, b, c = ids

    response = await _hybrid_rerank(test_session_factory, "alpha", top_k=3)
    order = [r.chunk_id for r in response.results]
    # Reranker scores: b(0.95) > c(0.50) > a(0.10)
    assert order == [b, c, a]
    scores = [r.score for r in response.results]
    assert scores == sorted(scores, reverse=True)


async def test_rerank_ordering_differs_from_hybrid_when_reranker_disagrees(
    test_session_factory,
) -> None:
    ids = await _manual_corpus(
        test_session_factory,
        contents=[
            "alpha alpha alpha [rerank:0.10]",  # strong lexical+semantic, poor rerank
            "rare word here [rerank:0.99]",     # poor RRF, best rerank
        ],
        vectors=[_basis(0), _basis(1)],
    )
    a, b = ids

    hybrid = await _hybrid(test_session_factory, "alpha", top_k=2)
    reranked = await _hybrid_rerank(test_session_factory, "alpha", top_k=2)

    assert hybrid.results[0].chunk_id == a, "hybrid should favour the repeated term"
    assert reranked.results[0].chunk_id == b, "rerank should favour the [rerank:0.99]"


# ---------------------------------------------------------------- top_k & limits
async def test_top_k_is_respected(test_session_factory) -> None:
    contents = [f"alpha doc {i} [rerank:{i / 10}]" for i in range(8)]
    vectors = [_basis(i) for i in range(8)]
    await _manual_corpus(test_session_factory, contents=contents, vectors=vectors)

    response = await _hybrid_rerank(test_session_factory, "alpha", top_k=3)
    assert len(response.results) == 3


async def test_candidate_limit_bounds_reranker_input(test_session_factory) -> None:
    """Reranker only sees the configured (bounded) candidate set, never the corpus."""
    rr = DeterministicFakeReranker()
    contents = [f"alpha doc {i}" for i in range(30)]
    vectors = [_basis(i % DIMENSION) for i in range(30)]
    await _manual_corpus(test_session_factory, contents=contents, vectors=vectors)

    settings = get_settings()
    await _hybrid_rerank(test_session_factory, "alpha", top_k=5, reranker=rr)

    # One rerank call, over at most RERANK_CANDIDATE_LIMIT documents.
    assert rr.call_count == 1
    assert rr.batch_sizes[0] <= settings.RERANK_CANDIDATE_LIMIT
    # And never fewer than top_k when the corpus is large enough.
    assert rr.batch_sizes[0] >= 5


async def test_query_embedded_once_not_per_rerank_candidate(test_session_factory) -> None:
    """Semantic embedder is called once; reranking adds no extra embeddings."""
    await _ingest(test_session_factory, slug="single-embed")

    async with test_session_factory() as session:
        embedding_service = _embedder()
        assert isinstance(embedding_service.provider, type(_CONFIGURED))
        service = HybridRerankSearchService(
            chunks=ChunkRepository(session),
            embedder=embedding_service,
            reranker=DeterministicFakeReranker(),
        )
        await service.search(SearchRequest(query="networking", top_k=3))
        # Fake provider counts embed() calls; exactly the one query embedding.
        assert embedding_service.provider.call_count == 1


# -------------------------------------------------- chunk ↔ result mapping correctness
async def test_chunk_result_mapping_is_correct(test_session_factory) -> None:
    """Every returned chunk_id must map to the content it was scored from."""
    ids = await _manual_corpus(
        test_session_factory,
        contents=["alpha [rerank:0.9]", "beta [rerank:0.1]"],
        vectors=[_basis(0), _basis(1)],
    )
    a, b = ids

    response = await _hybrid_rerank(test_session_factory, "alpha beta", top_k=2)
    by_id = {r.chunk_id: r for r in response.results}
    assert by_id[a].content.startswith("alpha")
    assert by_id[b].content.startswith("beta")
    assert by_id[a].score == pytest.approx(0.9)
    assert by_id[b].score == pytest.approx(0.1)


# --------------------------------------------------------------- filters retained
async def test_archived_documents_never_reach_reranker(test_session_factory) -> None:
    version_id = await _ingest(
        test_session_factory,
        slug="arch",
        content="# JWT\n\nJWT token validation.\n",
    )
    async with test_session_factory() as session:
        doc_id = (
            await session.execute(
                select(DocumentVersion.document_id).where(DocumentVersion.id == version_id)
            )
        ).scalar_one()
        doc = await session.get(Document, doc_id)
        doc.status = DocumentStatus.ARCHIVED
        await session.commit()

    rr = DeterministicFakeReranker()
    response = await _hybrid_rerank(test_session_factory, "JWT", top_k=5, reranker=rr)
    assert response.results == []
    # No candidates were produced, so the reranker was never called.
    assert rr.call_count == 0


async def test_superseded_version_never_reranked(test_session_factory) -> None:
    v1 = await _ingest(
        test_session_factory, slug="ver", content="# JWT\n\nLegacy JWT only in v1.\n"
    )
    v2 = await _ingest(
        test_session_factory, slug="ver", content="# JWT\n\nCurrent JWT guidance.\n"
    )
    assert v1 != v2

    response = await _hybrid_rerank(test_session_factory, "Legacy", top_k=10)
    assert all(r.document_version_id != v1 for r in response.results)


async def test_document_filter_applies_through_rerank(test_session_factory) -> None:
    await _ingest(test_session_factory, slug="doc-one", content="# A\n\nJWT tokens one.\n")
    await _ingest(test_session_factory, slug="doc-two", content="# B\n\nJWT tokens two.\n")
    async with test_session_factory() as session:
        doc_one = (
            await session.execute(select(Document.id).where(Document.slug == "doc-one"))
        ).scalar_one()

    response = await _hybrid_rerank(
        test_session_factory, "JWT", top_k=10, document_ids=[doc_one]
    )
    assert {r.document_id for r in response.results} == {doc_one}


# ----------------------------------------------------------------- edge cases
async def test_empty_candidate_set_returns_empty(test_session_factory) -> None:
    rr = DeterministicFakeReranker()
    response = await _hybrid_rerank(test_session_factory, "nothing here", top_k=5, reranker=rr)
    assert response.results == []
    assert response.fallback_used is False
    assert rr.call_count == 0


async def test_single_candidate(test_session_factory) -> None:
    ids = await _manual_corpus(
        test_session_factory, contents=["only one alpha [rerank:0.7]"], vectors=[_basis(0)]
    )
    response = await _hybrid_rerank(test_session_factory, "alpha", top_k=5)
    assert [r.chunk_id for r in response.results] == [ids[0]]


# --------------------------------------------------------------- failure / fallback
async def test_transient_failure_falls_back_to_rrf(test_session_factory) -> None:
    class DownReranker:
        name = "down"
        model = "down"

        async def rerank(self, query, documents):  # noqa: ANN001
            raise RerankTransientError("timeout")

    await _ingest(test_session_factory, slug="fb", content="# A\n\nJWT tokens.\n")

    async with test_session_factory() as session:
        service = HybridRerankSearchService(
            chunks=ChunkRepository(session),
            embedder=_embedder(),
            reranker=DownReranker(),
            reranking_service=RerankingService(DownReranker(), fallback_to_rrf=True),
        )
        response = await service.search(SearchRequest(query="JWT", top_k=5))

    assert response.fallback_used is True
    assert response.results, "fallback still returns results (RRF order)"
    assert all(r.fallback_used for r in response.results)
    assert all(r.score == 0.0 for r in response.results)


async def test_permanent_failure_propagates(test_session_factory) -> None:
    from app.rerankers.base import RerankPermanentError

    class BadKey:
        name = "cohere"
        model = "rerank-v3"

        async def rerank(self, query, documents):  # noqa: ANN001
            raise RerankPermanentError("bad key")

    await _ingest(test_session_factory, slug="perm", content="# A\n\nJWT tokens.\n")
    with pytest.raises(RerankPermanentError):
        async with test_session_factory() as session:
            service = HybridRerankSearchService(
                chunks=ChunkRepository(session),
                embedder=_embedder(),
                reranker=BadKey(),
                reranking_service=RerankingService(BadKey(), fallback_to_rrf=True),
            )
            await service.search(SearchRequest(query="JWT", top_k=5))
