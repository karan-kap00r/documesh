"""Integration tests for semantic search (Step 5).

Real PostgreSQL + pgvector in the ``documesh_test`` database; the fake
embedding provider supplies deterministic vectors so ordering is exact and
reproducible.

Corpus design
-------------
Every document ingests with the SAME fake provider, so each chunk's stored
vector is ``fake._vector_for(chunk.content)``. A "query" is therefore expressed
by embedding the exact text that was used for a chunk — that text's nearest
neighbour is that chunk with cosine distance ``0`` (similarity ``1.0``). This
makes nearest-neighbour *ordering* deterministic without hand-crafting vectors,
while dedicated tests insert hand-picked vectors directly for a clean,
control-flow-free check of the pgvector operator itself.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import select, update

from app.core.config import get_settings
from app.core.exceptions import DocuMeshError, ValidationError
from app.db.models.document import Chunk, Document, DocumentVersion, IngestionJob
from app.db.repositories import ChunkRepository
from app.documents.enums import (
    DocumentStatus,
    IngestionJobStatus,
    VersionStatus,
)
from app.embeddings.factory import create_embedding_provider
from app.embeddings.service import EmbeddingService
from app.ingestion.jobs.schemas import IngestionPayload
from app.ingestion.jobs.service import IngestionJobService
from app.search.schemas import SearchRequest
from app.search.service import SearchService
from app.workers.ingestion import IngestionWorker
from tests.conftest import document_payload

pytestmark = pytest.mark.asyncio

DIMENSION = get_settings().EMBEDDING_DIMENSION
#: The configured provider/model — the manual corpus below must be labelled with
#: the same provenance search filters on, or it would be (correctly) excluded.
_CONFIGURED = create_embedding_provider(get_settings())
CONFIGURED_MODEL = _CONFIGURED.model
CONFIGURED_PROVIDER = _CONFIGURED.name


# ------------------------------------------------------------------ helpers
def _embedder() -> EmbeddingService:
    # Use the configured provider so chunk and query vectors share a space.
    return EmbeddingService(
        create_embedding_provider(get_settings()),
        batch_size=get_settings().EMBEDDING_BATCH_SIZE,
    )


async def _ingest_with_embeddings(sf, **overrides: object):
    """Enqueue a job, drain it through a worker, and return the version id."""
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
    # Drain until THIS job is terminal. ``_claim_one`` can legitimately return a
    # different (or no) job on an early pass if ``available_at`` has not yet
    # elapsed, so never assume the first claim is ours.
    for _ in range(50):
        async with sf() as session:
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
        job = await session.get(IngestionJob, job_id)
        assert job is not None and job.status == IngestionJobStatus.COMPLETED, job
        return job.document_version_id


#: Large enough to chunk into several pieces (CHUNK_SIZE_CHARS = 1200).
_LARGE_CONTENT = "\n\n".join(
    f"## Section {i}\n\n" + " ".join(f"sentence{i}x{j} about networking." for j in range(60))
    for i in range(4)
)


async def _ingest_multi_chunk(sf, **overrides: object) -> int:
    return await _ingest_with_embeddings(
        sf, content=_LARGE_CONTENT, **{"slug": "multi-chunk", **overrides}
    )


async def _search(sf, query: str, *, top_k: int | None = None, document_ids=None):
    # Step 5 tests exercise the SEMANTIC contract (cosine similarity scores);
    # hybrid/lexical behaviour is covered by tests/integration/test_hybrid.py.
    async with sf() as session:
        service = SearchService(
            chunks=ChunkRepository(session),
            embedder=_embedder(),
        )
        request = SearchRequest(
            query=query, top_k=top_k, document_ids=document_ids, mode="semantic"
        )
        return await service.search(request)


# ------------------------------------------------------------- valid search
async def test_valid_search_returns_results(test_session_factory) -> None:
    version_id = await _ingest_with_embeddings(test_session_factory)
    async with test_session_factory() as session:
        rows = (
            await session.execute(
                select(Chunk)
                .where(Chunk.document_version_id == version_id)
                .order_by(Chunk.chunk_index)
            )
        ).scalars().all()
    first = rows[0]

    response = await _search(test_session_factory, first.content, top_k=5)

    assert response.query == first.content
    assert response.results, "expected at least one result"
    top = response.results[0]
    assert top.chunk_id == first.id
    assert top.document_version_id == version_id
    assert top.content == first.content
    # Identical text ⇒ identical vector ⇒ cosine distance 0 ⇒ similarity 1.
    assert top.score == pytest.approx(1.0, abs=1e-6)
    for item in response.results:
        assert -1.0 <= item.score <= 1.0


async def test_scores_are_descending(test_session_factory) -> None:
    version_id = await _ingest_with_embeddings(test_session_factory)
    async with test_session_factory() as session:
        row = (
            await session.execute(
                select(Chunk).where(Chunk.document_version_id == version_id).limit(1)
            )
        ).scalar_one()

    response = await _search(test_session_factory, row.content, top_k=10)
    scores = [r.score for r in response.results]
    assert scores == sorted(scores, reverse=True), "ranking must be best-first"


async def test_number_of_results_respects_top_k(test_session_factory) -> None:
    version_id = await _ingest_multi_chunk(test_session_factory)
    async with test_session_factory() as session:
        total = len(
            (
                await session.execute(
                    select(Chunk).where(Chunk.document_version_id == version_id)
                )
            ).scalars().all()
        )

    query = "bridge network"
    assert total >= 2, f"fixture must chunk into multiple pieces, got {total}"
    two = await _search(test_session_factory, query, top_k=2)
    assert len(two.results) == 2

    # top_k larger than the corpus simply returns everything available.
    big = await _search(test_session_factory, query, top_k=50)
    assert len(big.results) == total


# --------------------------------------------------------------- top_k bounds
async def test_top_k_default_applied(test_session_factory) -> None:
    await _ingest_with_embeddings(test_session_factory)
    response = await _search(test_session_factory, "networking", top_k=None)
    assert len(response.results) <= get_settings().SEARCH_DEFAULT_TOP_K


async def test_top_k_above_max_rejected_by_service(test_session_factory) -> None:
    max_k = get_settings().SEARCH_MAX_TOP_K
    async with test_session_factory() as session:
        service = SearchService(chunks=ChunkRepository(session), embedder=_embedder())
        # ``model_construct`` skips schema validation, so this exercises the
        # service-level guard rather than Pydantic.
        request = SearchRequest.model_construct(query="auth", top_k=max_k + 1)
        with pytest.raises(ValidationError, match="top_k"):
            await service.search(request)


# ------------------------------------------------------------- query length
async def test_query_too_long_rejected_by_service(test_session_factory) -> None:
    limit = get_settings().SEARCH_MAX_QUERY_LENGTH
    async with test_session_factory() as session:
        service = SearchService(chunks=ChunkRepository(session), embedder=_embedder())
        # Bypass schema validation to exercise the service-level length guard.
        request = SearchRequest.model_construct(query="x" * (limit + 1), top_k=None)
        with pytest.raises(ValidationError, match="at most"):
            await service.search(request)


# ------------------------------------------------------------------- no rows
async def test_no_results_returns_empty_list(test_session_factory) -> None:
    response = await _search(test_session_factory, "nothing has been ingested")
    assert response.results == []


# ------------------------------------------------------- eligibility filters
async def test_archived_document_excluded(test_session_factory) -> None:
    version_id = await _ingest_with_embeddings(test_session_factory)
    async with test_session_factory() as session:
        sample = (
            await session.execute(
                select(Chunk.content)
                .where(Chunk.document_version_id == version_id)
                .limit(1)
            )
        ).scalar_one()
        document_id = (
            await session.execute(
                select(DocumentVersion.document_id).where(DocumentVersion.id == version_id)
            )
        ).scalar_one()
        doc = await session.get(Document, document_id)
        doc.status = DocumentStatus.ARCHIVED
        await session.commit()

    response = await _search(test_session_factory, sample, top_k=10)
    assert response.results == [], "archived documents must not be searchable"


async def test_superseded_version_excluded(test_session_factory) -> None:
    """Only the document's ACTIVE version is searched."""
    v1 = await _ingest_with_embeddings(test_session_factory, slug="versions-search")
    extra = "\n\n## New Section\n\nThis content only exists in version two.\n"
    v2 = await _ingest_with_embeddings(
        test_session_factory,
        slug="versions-search",
        content=document_payload()["content"] + extra,
    )
    assert v1 != v2

    async with test_session_factory() as session:
        old_chunk = (
            await session.execute(
                select(Chunk)
                .where(Chunk.document_version_id == v1)
                .order_by(Chunk.chunk_index)
                .limit(1)
            )
        ).scalar_one()

    # Searching for the v1 chunk text must not return the superseded v1 row.
    response = await _search(test_session_factory, old_chunk.content, top_k=50)
    returned_versions = {r.document_version_id for r in response.results}
    assert v1 not in returned_versions
    assert v2 in returned_versions


async def test_chunks_without_embeddings_excluded(test_session_factory) -> None:
    version_id = await _ingest_with_embeddings(test_session_factory)
    async with test_session_factory() as session:
        target = (
            await session.execute(
                select(Chunk)
                .where(Chunk.document_version_id == version_id)
                .order_by(Chunk.chunk_index)
                .limit(1)
            )
        ).scalar_one()
        # Strip the vector: the chunk becomes ineligible but still exists.
        await session.execute(
            update(Chunk)
            .where(Chunk.id == target.id)
            .values(
                embedding=None,
                embedding_provider=None,
                embedding_model=None,
                embedded_at=None,
            )
        )
        await session.commit()

    response = await _search(test_session_factory, target.content, top_k=50)
    assert target.id not in {r.chunk_id for r in response.results}


async def test_incompatible_embedding_model_excluded(test_session_factory) -> None:
    version_id = await _ingest_with_embeddings(test_session_factory)
    async with test_session_factory() as session:
        chunks = (
            await session.execute(
                select(Chunk).where(Chunk.document_version_id == version_id)
            )
        ).scalars().all()
        # Re-label every vector as if produced by a different model.
        await session.execute(
            update(Chunk)
            .where(Chunk.document_version_id == version_id)
            .values(embedding_model="some-other-model")
        )
        await session.commit()
        sample = chunks[0].content

    response = await _search(test_session_factory, sample, top_k=50)
    assert response.results == [], "vectors from another model must not be compared"


async def test_incompatible_provider_excluded(test_session_factory) -> None:
    version_id = await _ingest_with_embeddings(test_session_factory)
    async with test_session_factory() as session:
        sample = (
            await session.execute(
                select(Chunk.content)
                .where(Chunk.document_version_id == version_id)
                .limit(1)
            )
        ).scalar_one()
        await session.execute(
            update(Chunk)
            .where(Chunk.document_version_id == version_id)
            .values(embedding_provider="openai")
        )
        await session.commit()

    response = await _search(test_session_factory, sample, top_k=50)
    assert response.results == []


# ----------------------------------------------------------- document filter
async def test_document_filter_restricts_results(test_session_factory) -> None:
    v1 = await _ingest_with_embeddings(test_session_factory, slug="doc-one")
    v2 = await _ingest_with_embeddings(
        test_session_factory,
        slug="doc-two",
        content="# Other\n\nDifferent material about queues.\n",
    )

    async with test_session_factory() as session:
        doc1 = (
            await session.execute(
                select(DocumentVersion.document_id).where(DocumentVersion.id == v1)
            )
        ).scalar_one()
        doc2 = (
            await session.execute(
                select(DocumentVersion.document_id).where(DocumentVersion.id == v2)
            )
        ).scalar_one()
        sample = (
            await session.execute(
                select(Chunk.content)
                .where(Chunk.document_version_id == v2)
                .limit(1)
            )
        ).scalar_one()

    response = await _search(
        test_session_factory, sample, top_k=50, document_ids=[doc1]
    )
    assert {r.document_id for r in response.results} == {doc1}
    assert doc2 not in {r.document_id for r in response.results}


async def test_document_filter_empty_list_returns_nothing(test_session_factory) -> None:
    await _ingest_with_embeddings(test_session_factory)
    response = await _search(test_session_factory, "networking", top_k=5, document_ids=[])
    assert response.results == []


# --------------------------------------------------------- provider failure
async def test_provider_failure_propagates_as_app_error(
    test_session_factory, monkeypatch
) -> None:
    from app.embeddings.base import EmbeddingTransientError

    async def boom(self, texts):  # noqa: ANN001
        raise EmbeddingTransientError("provider down")

    monkeypatch.setattr(EmbeddingService, "embed_texts", boom)

    with pytest.raises(DocuMeshError):
        await _search(test_session_factory, "anything")


# ---------------------------------------------- deterministic ANN ordering
async def _manual_corpus(sf) -> dict[str, int]:
    """Insert chunks with hand-picked orthogonal vectors.

    All three are eligible (ACTIVE document + ACTIVE version + embedding set +
    fake provenance), so the only differentiator is direction:

    * ``a`` → [1, 0, 0, ...]
    * ``b`` → [0, 1, 0, ...]
    * ``c`` → [0, 0, 1, ...]

    A query along ``a`` is at distance 0 from ``a`` and distance 1 from both
    ``b`` and ``c`` — so ``a`` must rank strictly first, and the trailing two
    are separated deterministically by chunk id.
    """
    def basis(index: int) -> list[float]:
        vec = [0.0] * DIMENSION
        vec[index] = 1.0
        return vec

    async with sf() as session:
        doc = Document(
            title="Manual",
            slug="manual-corpus",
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

        ids = {}
        for name, index, text in (
            ("a", 0, "alpha"),
            ("b", 1, "bravo"),
            ("c", 2, "charlie"),
        ):
            chunk = Chunk(
                document_version_id=version.id,
                chunk_index=index,
                content=text,
                size_units=len(text),
                size_unit="characters",
                chunk_metadata={},
                embedding=basis(index),
                embedding_provider=CONFIGURED_PROVIDER,
                embedding_model=CONFIGURED_MODEL,
                embedded_at=datetime.now(UTC),
            )
            session.add(chunk)
            await session.flush()
            ids[name] = chunk.id
        await session.commit()
        return ids


async def test_deterministic_nearest_neighbour_ordering(test_session_factory) -> None:
    ids = await _manual_corpus(test_session_factory)

    # Query along the "a" axis (same model provenance as the corpus).
    async with test_session_factory() as session:
        from app.db.repositories import ChunkRepository

        query_vec = [0.0] * DIMENSION
        query_vec[0] = 1.0
        matches = await ChunkRepository(session).search_by_embedding(
            query_vec,
            limit=3,
            embedding_model=CONFIGURED_MODEL,
            embedding_provider=CONFIGURED_PROVIDER,
        )

    assert [m.chunk.id for m in matches] == [ids["a"], ids["b"], ids["c"]]
    # The repository now exposes a uniform higher-is-better ``score`` =
    # -cosine_distance, so identical direction → 0.0 (best) and orthogonal → -1.0.
    assert matches[0].score == pytest.approx(0.0, abs=1e-9)
    assert matches[1].score == pytest.approx(-1.0, abs=1e-9)
    assert matches[2].score == pytest.approx(-1.0, abs=1e-9)
    # Similarity is strictly descending and matches 1 - distance = 1 + score.
    similarities = [round(1.0 + m.score, 6) for m in matches]
    assert similarities == [1.0, 0.0, 0.0]


async def test_deterministic_ordering_opposite_query(test_session_factory) -> None:
    ids = await _manual_corpus(test_session_factory)

    async with test_session_factory() as session:
        from app.db.repositories import ChunkRepository

        query_vec = [0.0] * DIMENSION
        query_vec[2] = 1.0  # along the "c" axis
        matches = await ChunkRepository(session).search_by_embedding(
            query_vec,
            limit=3,
            embedding_model=CONFIGURED_MODEL,
            embedding_provider=CONFIGURED_PROVIDER,
        )

    assert matches[0].chunk.id == ids["c"]
    assert matches[0].score == pytest.approx(0.0, abs=1e-9)
