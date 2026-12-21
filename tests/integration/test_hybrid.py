"""Hybrid retrieval integration tests (Step 6).

Real PostgreSQL + pgvector + FTS in the ``documesh_test`` database. Documents are
ingested through the worker so chunks carry real embeddings AND a real generated
``search_vector``.

Corpus strategy
---------------
Two documents are used:

* ``jwt``     — text heavy in the exact term ``JWT`` (lexical signal).
* ``tokens``  — text about "authentication tokens" with NO ``JWT`` string
  (semantic-ish signal; the fake provider is not truly semantic, so where a test
  needs a purely-lexical vs purely-semantic split it inserts hand-picked vectors).

Where a test needs an exact, deterministic ranking split between the two
retrievers, it inserts chunks with controlled vectors (``_manual_corpus``) so the
semantic order is known, while the text controls the lexical order.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import select, update

from app.core.config import get_settings
from app.db.models.document import Chunk, Document, DocumentVersion
from app.db.repositories import ChunkRepository
from app.documents.enums import DocumentStatus, IngestionJobStatus, VersionStatus
from app.embeddings.factory import create_embedding_provider
from app.embeddings.service import EmbeddingService
from app.ingestion.jobs.schemas import IngestionPayload
from app.ingestion.jobs.service import IngestionJobService
from app.search.schemas import SearchRequest
from app.search.service import (
    HybridSearchService,
    LexicalSearchService,
    SemanticSearchService,
)
from app.workers.ingestion import IngestionWorker
from tests.conftest import document_payload

pytestmark = pytest.mark.asyncio

DIMENSION = get_settings().EMBEDDING_DIMENSION
_CONFIGURED = create_embedding_provider(get_settings())
CONFIGURED_MODEL = _CONFIGURED.model
CONFIGURED_PROVIDER = _CONFIGURED.name


# ------------------------------------------------------------------ helpers
def _embedder() -> EmbeddingService:
    return EmbeddingService(
        create_embedding_provider(get_settings()),
        batch_size=get_settings().EMBEDDING_BATCH_SIZE,
    )


async def _ingest(sf, **overrides: object) -> int:
    async with sf() as session:
        job, _ = await IngestionJobService(session).enqueue(
            IngestionPayload.model_validate(document_payload(**overrides))
        )
        job_id = job.id
    worker = IngestionWorker(
        sf,
        poll_interval=0.01,
        processing_timeout=60,
        recovery_interval=0.0,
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


async def _hybrid(sf, query: str, *, top_k: int | None = None, document_ids=None):
    async with sf() as session:
        service = HybridSearchService(
            chunks=ChunkRepository(session), embedder=_embedder()
        )
        return await service.search(
            SearchRequest(
                query=query, top_k=top_k, document_ids=document_ids, mode="hybrid"
            )
        )


async def _lexical(sf, query: str, *, top_k: int | None = None):
    async with sf() as session:
        service = LexicalSearchService(chunks=ChunkRepository(session))
        return await service.search(
            SearchRequest(query=query, top_k=top_k, mode="lexical")
        )


async def _semantic(sf, query: str, *, top_k: int | None = None):
    async with sf() as session:
        service = SemanticSearchService(
            chunks=ChunkRepository(session), embedder=_embedder()
        )
        return await service.search(
            SearchRequest(query=query, top_k=top_k, mode="semantic")
        )


async def _manual_corpus(sf, *, contents: list[str], vectors: list[list[float]]):
    """Insert one ACTIVE doc/version with chunks having explicit content+vectors.

    Returns the created chunk ids in insertion order.
    """
    assert len(contents) == len(vectors)
    async with sf() as session:
        doc = Document(
            title="Manual",
            slug="manual-hybrid",
            technology="test",
            document_type="DOCUMENTATION",
            source_type="MANUAL",
            status=DocumentStatus.ACTIVE,
        )
        session.add(doc)
        await session.flush()
        version = DocumentVersion(
            document_id=doc.id,
            version_number=1,
            content_hash="0" * 64,
            raw_content="x",
            normalized_content="x",
            status=VersionStatus.ACTIVE,
        )
        session.add(version)
        await session.flush()
        ids = []
        for index, (text, vec) in enumerate(zip(contents, vectors, strict=True)):
            chunk = Chunk(
                document_version_id=version.id,
                chunk_index=index,
                content=text,
                size_units=len(text),
                size_unit="characters",
                chunk_metadata={},
                embedding=vec,
                embedding_provider=CONFIGURED_PROVIDER,
                embedding_model=CONFIGURED_MODEL,
                embedded_at=datetime.now(UTC),
            )
            session.add(chunk)
            await session.flush()
            ids.append(chunk.id)
        await session.commit()
        return ids


def _basis(index: int) -> list[float]:
    vec = [0.0] * DIMENSION
    vec[index] = 1.0
    return vec


# --------------------------------------------------------------- lexical search
async def test_lexical_finds_exact_terminology(test_session_factory) -> None:
    await _ingest(
        test_session_factory,
        slug="jwt-doc",
        content="# Auth\n\nThe service issues JWT access tokens.\n",
    )
    await _ingest(
        test_session_factory,
        slug="queue-doc",
        content="# Queues\n\nMessages are durable and ordered.\n",
    )

    response = await _lexical(test_session_factory, "JWT", top_k=10)

    assert response.mode == "lexical"
    assert response.results, "lexical search must match the exact term"
    assert any("JWT" in r.content for r in response.results)
    # The unrelated document must not match the term "JWT".
    assert all("Queues" not in r.content for r in response.results)


async def test_lexical_stopword_only_query_returns_nothing(test_session_factory) -> None:
    await _ingest(test_session_factory)
    response = await _lexical(test_session_factory, "the and of", top_k=10)
    assert response.results == []


async def test_semantic_still_works(test_session_factory) -> None:
    await _ingest(test_session_factory, slug="sem-doc")
    response = await _semantic(test_session_factory, "networking", top_k=5)
    assert response.mode == "semantic"
    assert response.results
    assert all(-1.0 <= r.score <= 1.0 for r in response.results)


# ----------------------------------------------------------------- hybrid basics
async def test_hybrid_returns_fused_results_with_ranks(test_session_factory) -> None:
    await _ingest(
        test_session_factory,
        slug="jwt-doc",
        content="# Auth\n\nJWT access tokens authenticate every request.\n",
    )
    response = await _hybrid(test_session_factory, "JWT authentication", top_k=5)

    assert response.mode == "hybrid"
    assert response.results
    for item in response.results:
        # Fusion score is small & positive, distinct from cosine [-1,1].
        assert 0 < item.score <= 1.0
        assert item.semantic_rank is not None or item.lexical_rank is not None


async def test_hybrid_scores_are_descending(test_session_factory) -> None:
    await _ingest(
        test_session_factory,
        slug="jwt-doc",
        content="# Auth\n\nJWT access tokens. JWT refresh tokens. Token validation.\n",
    )
    response = await _hybrid(test_session_factory, "JWT token", top_k=10)
    scores = [r.score for r in response.results]
    assert scores == sorted(scores, reverse=True)


async def test_hybrid_dedups_chunk_in_both_lists(test_session_factory) -> None:
    # Content rich in the query term → the chunk is very likely in BOTH lists.
    await _ingest(
        test_session_factory,
        slug="dup-doc",
        content="# JWT\n\nJWT JWT JWT token authentication JWT validation.\n",
    )
    response = await _hybrid(test_session_factory, "JWT token", top_k=10)

    ids = [r.chunk_id for r in response.results]
    assert len(ids) == len(set(ids)), "each chunk must appear at most once"

    # At least one chunk should show up in both retrievers for this query.
    both = [
        r for r in response.results if r.semantic_rank and r.lexical_rank
    ]
    assert both, "expected an overlap chunk ranked by both retrievers"
    # Its fused score should exceed either single contribution (sum of both).
    overlap = both[0]
    rrf_k = get_settings().RRF_K
    expected = 1 / (rrf_k + overlap.semantic_rank) + 1 / (rrf_k + overlap.lexical_rank)
    assert overlap.score == pytest.approx(round(expected, 6), abs=1e-6)


# ------------------------------------------------- deterministic known rankings
async def test_deterministic_fusion_ordering(test_session_factory) -> None:
    """Semantic order (by vector) and lexical order (by term frequency) differ.

    * chunk A (axis 0) is the closest vector  → semantic rank 1
    * chunk B (axis 1) mentions "alpha" most → lexical rank 1
    * chunk C (axis 2) is far, low term freq → low in both

    With RRF the shared/strong candidate wins; we assert an exact ordering that
    the formula produces, making the test deterministic.
    """
    ids = await _manual_corpus(
        test_session_factory,
        contents=[
            "alpha alpha alpha beta",   # A: strong lexical, closest vector
            "alpha gamma delta",        # B: weaker lexical, 2nd vector
            "epsilon zeta eta",         # C: no alpha, farthest vector
        ],
        vectors=[_basis(0), _basis(1), _basis(2)],
    )
    a, b, c = ids

    async with test_session_factory() as session:
        repo = ChunkRepository(session)
        # Semantic query along axis 0 → order A, B, C.
        semantic = await repo.search_by_embedding(
            _basis(0),
            limit=10,
            embedding_model=CONFIGURED_MODEL,
            embedding_provider=CONFIGURED_PROVIDER,
        )
        # Lexical "alpha" → A (freq 3) then B (freq 1); C absent.
        lexical = await repo.search_lexical("alpha", limit=10)

    assert [m.chunk.id for m in semantic] == [a, b, c]
    assert [m.chunk.id for m in lexical] == [a, b]

    # Fuse manually with the same constant the service uses and assert order.
    from app.search.fusion import RankedItem, reciprocal_rank_fusion

    fused = reciprocal_rank_fusion(
        [
            [RankedItem(chunk_id=m.chunk.id, retriever="semantic", payload=m) for m in semantic],
            [RankedItem(chunk_id=m.chunk.id, retriever="lexical", payload=m) for m in lexical],
        ],
        k=get_settings().RRF_K,
        limit=10,
    )
    # A is #1 in both → wins. B is #2 semantic + #2 lexical. C is #3 semantic only.
    assert [f.chunk_id for f in fused] == [a, b, c]


# ------------------------------------------------------------- candidate breadth
async def test_candidate_expansion_exceeds_top_k(test_session_factory) -> None:
    """Hybrid pulls top_k*multiplier candidates per retriever before trimming."""
    # Build enough chunks that a small top_k can't see them all in one list.
    contents = [f"term common filler number {i}" for i in range(12)]
    vectors = [_basis(i % DIMENSION) for i in range(12)]
    await _manual_corpus(test_session_factory, contents=contents, vectors=vectors)

    settings = get_settings()
    top_k = 2
    # Capture candidate counts by exercising the retrievers directly with the
    # exact limit the service computes.
    candidate_limit = top_k * settings.HYBRID_CANDIDATE_MULTIPLIER
    async with test_session_factory() as session:
        repo = ChunkRepository(session)
        semantic = await repo.search_by_embedding(
            _basis(0),
            limit=candidate_limit,
            embedding_model=CONFIGURED_MODEL,
            embedding_provider=CONFIGURED_PROVIDER,
        )
        lexical = await repo.search_lexical("common", limit=candidate_limit)

    assert len(semantic) == candidate_limit
    assert len(lexical) == candidate_limit

    # The fused service still returns only top_k.
    response = await _hybrid(test_session_factory, "common", top_k=top_k)
    assert len(response.results) <= top_k


async def test_hybrid_enforces_top_k(test_session_factory) -> None:
    contents = [f"alpha doc {i}" for i in range(10)]
    vectors = [_basis(i) for i in range(10)]
    await _manual_corpus(test_session_factory, contents=contents, vectors=vectors)

    response = await _hybrid(test_session_factory, "alpha", top_k=3)
    assert len(response.results) == 3


# ------------------------------------------------------------- single-list cases
async def test_lexical_only_candidate_survives_fusion(test_session_factory) -> None:
    """A chunk with no embedding but exact text must appear via lexical only."""
    ids = await _manual_corpus(
        test_session_factory,
        contents=["needle in haystack", "unrelated content"],
        vectors=[_basis(0), _basis(1)],
    )
    # Remove the embedding from the "needle" chunk → semantic can't see it.
    async with test_session_factory() as session:
        await session.execute(
            update(Chunk)
            .where(Chunk.id == ids[0])
            .values(
                embedding=None,
                embedding_provider=None,
                embedding_model=None,
                embedded_at=None,
            )
        )
        await session.commit()

    response = await _hybrid(test_session_factory, "needle", top_k=10)
    needle = next((r for r in response.results if r.chunk_id == ids[0]), None)
    assert needle is not None, "lexical-only chunk must still be returned"
    assert needle.semantic_rank is None
    assert needle.lexical_rank is not None


async def test_semantic_only_candidate_survives_fusion(test_session_factory) -> None:
    """A chunk whose text lacks the query term is still found by the vector path."""
    ids = await _manual_corpus(
        test_session_factory,
        contents=["completely different words here", "zzz qqq"],
        vectors=[_basis(0), _basis(1)],
    )
    # Query has no lexical overlap with chunk[0]'s text but its vector matches.
    async with test_session_factory() as session:
        repo = ChunkRepository(session)
        lexical = await repo.search_lexical("kangaroo", limit=10)
    assert lexical == [], "no lexical match expected for 'kangaroo'"

    # Hybrid still returns the semantically-nearest chunk (semantic-only hit).
    response = await _hybrid(test_session_factory, "kangaroo", top_k=10)
    sem_only = [r for r in response.results if r.lexical_rank is None and r.semantic_rank]
    assert sem_only, "semantic-only candidates must survive fusion"
    assert sem_only[0].chunk_id == ids[0]


# --------------------------------------------------------------- filtering rules
async def test_archived_document_excluded_from_both(test_session_factory) -> None:
    version_id = await _ingest(
        test_session_factory,
        slug="arch-hybrid",
        content="# JWT\n\nJWT tokens are used for authentication.\n",
    )
    async with test_session_factory() as session:
        sample = (
            await session.execute(
                select(Chunk.content).where(Chunk.document_version_id == version_id).limit(1)
            )
        ).scalar_one()
        doc_id = (
            await session.execute(
                select(DocumentVersion.document_id).where(DocumentVersion.id == version_id)
            )
        ).scalar_one()
        doc = await session.get(Document, doc_id)
        doc.status = DocumentStatus.ARCHIVED
        await session.commit()

    # Neither lexical nor hybrid should surface an archived document.
    assert (await _lexical(test_session_factory, "JWT", top_k=10)).results == []
    assert (await _hybrid(test_session_factory, "JWT", top_k=10)).results == []
    # Sanity: the text still exists in the table (soft delete preserves rows).
    assert sample


async def test_superseded_version_excluded_from_lexical(test_session_factory) -> None:
    v1 = await _ingest(
        test_session_factory,
        slug="ver-hybrid",
        content="# JWT\n\nLegacy JWT wording only in version one.\n",
    )
    v2 = await _ingest(
        test_session_factory,
        slug="ver-hybrid",
        content="# JWT\n\nRewritten guidance for version two.\n",
    )
    assert v1 != v2

    response = await _lexical(test_session_factory, "Legacy", top_k=10)
    # "Legacy" only exists in the superseded v1 → must not be returned.
    assert all(r.document_version_id != v1 for r in response.results)


async def test_document_filter_applies_to_both_retrievers(test_session_factory) -> None:
    await _ingest(
        test_session_factory,
        slug="doc-one",
        content="# JWT\n\nJWT tokens in document one.\n",
    )
    await _ingest(
        test_session_factory,
        slug="doc-two",
        content="# JWT\n\nJWT tokens in document two.\n",
    )
    async with test_session_factory() as session:
        doc_one = (
            await session.execute(select(Document.id).where(Document.slug == "doc-one"))
        ).scalar_one()

    response = await _hybrid(
        test_session_factory, "JWT", top_k=10, document_ids=[doc_one]
    )
    assert {r.document_id for r in response.results} == {doc_one}

    lexical = await _lexical(test_session_factory, "JWT", top_k=10)
    assert len(lexical.results) >= 2, "unfiltered lexical should see both docs"


# ------------------------------------------------------------------- empty / err
async def test_empty_corpus_returns_empty(test_session_factory) -> None:
    response = await _hybrid(test_session_factory, "nothing here", top_k=5)
    assert response.results == []


async def test_embedding_provider_failure_propagates(test_session_factory, monkeypatch) -> None:
    from app.core.exceptions import DocuMeshError
    from app.embeddings.base import EmbeddingTransientError

    async def boom(self, texts):  # noqa: ANN001
        raise EmbeddingTransientError("provider down")

    monkeypatch.setattr(EmbeddingService, "embed_texts", boom)

    with pytest.raises(DocuMeshError):
        await _hybrid(test_session_factory, "anything")


async def test_lexical_mode_needs_no_embedding(test_session_factory, monkeypatch) -> None:
    """Lexical-only must succeed even if embedding is broken."""
    from app.embeddings.base import EmbeddingTransientError

    await _ingest(
        test_session_factory, slug="lex-only", content="# JWT\n\nJWT here.\n"
    )

    async def boom(self, texts):  # noqa: ANN001
        raise EmbeddingTransientError("provider down")

    monkeypatch.setattr(EmbeddingService, "embed_texts", boom)

    response = await _lexical(test_session_factory, "JWT", top_k=5)
    assert response.results, "lexical search must not depend on the embedder"
