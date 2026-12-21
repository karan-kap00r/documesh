"""Search API tests for Step 7 ``hybrid_rerank`` mode (HTTP contract).

Drive the real endpoint: hybrid retrieval → RRF → fake reranker → top-K. These
assert the public response shape, mode dispatch, ordering signal and failure
behaviour at the HTTP boundary.
"""

from __future__ import annotations

import pytest

from app.core.config import get_settings
from app.embeddings.factory import create_embedding_provider
from app.embeddings.service import EmbeddingService
from tests.conftest import document_payload

pytestmark = pytest.mark.asyncio

SEARCH_URL = "/api/v1/search"


def _embedder() -> EmbeddingService:
    s = get_settings()
    return EmbeddingService(create_embedding_provider(s), batch_size=s.EMBEDDING_BATCH_SIZE)


async def _drain_until(sf, worker, job_id: int, api) -> None:
    for _ in range(50):
        status = (await api.get(f"/api/v1/ingestion-jobs/{job_id}")).json()
        if status["status"] in ("COMPLETED", "FAILED"):
            return
        claimed = await worker._claim_one()
        if claimed is not None:
            await worker._process(claimed[0])


async def _ingest(api, **overrides: object) -> dict:
    from app.db.session import create_engine
    from app.db.session import create_session_factory as _csf
    from app.workers.ingestion import IngestionWorker

    resp = await api.post("/api/v1/documents", document_payload(**overrides))
    assert resp.status_code == 202, resp.text
    job = resp.json()
    engine = create_engine()
    sf = _csf(engine)
    try:
        worker = IngestionWorker(
            sf, poll_interval=0.01, processing_timeout=60, recovery_interval=0.0,
            embedder=_embedder(),
        )
        await _drain_until(sf, worker, job["job_id"], api)
    finally:
        await engine.dispose()
    status = (await api.get(f"/api/v1/ingestion-jobs/{job['job_id']}")).json()
    assert status["status"] == "COMPLETED", status
    return status


async def test_hybrid_rerank_mode_returns_reranked_results(api) -> None:
    await _ingest(
        api, slug="jwt", content="# JWT\n\nJWT token validation authenticates requests.\n"
    )
    resp = await api.post(
        SEARCH_URL, json={"query": "JWT token validation", "mode": "hybrid_rerank", "top_k": 5}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["mode"] == "hybrid_rerank"
    assert body["fallback_used"] is False
    assert body["results"]

    item = body["results"][0]
    assert set(item) == {
        "chunk_id",
        "document_id",
        "document_version_id",
        "content",
        "mode",
        "score",
        "semantic_rank",
        "lexical_rank",
        "rrf_score",
        "fallback_used",
        "document_title",
        "document_source_uri",
        "section_title",
        "heading_path",
        "chunk_index",
    }
    assert item["mode"] == "hybrid_rerank"
    assert item["rrf_score"] is not None
    assert item["fallback_used"] is False


async def test_hybrid_rerank_ordering_is_score_descending(api) -> None:
    await _ingest(api, slug="a", content="# A\n\nJWT alpha beta gamma delta.\n")
    await _ingest(api, slug="b", content="# B\n\nQueues and workers and messages.\n")
    resp = await api.post(
        SEARCH_URL, json={"query": "JWT queues", "mode": "hybrid_rerank", "top_k": 10}
    )
    scores = [r["score"] for r in resp.json()["results"]]
    assert scores == sorted(scores, reverse=True)


async def test_hybrid_rerank_top_k_respected(api) -> None:
    for i in range(5):
        await _ingest(api, slug=f"doc-{i}", content=f"# D{i}\n\nJWT tokens number {i}.\n")
    resp = await api.post(
        SEARCH_URL, json={"query": "JWT", "mode": "hybrid_rerank", "top_k": 2}
    )
    assert len(resp.json()["results"]) == 2


async def test_hybrid_rerank_archived_excluded(api) -> None:
    status = await _ingest(api, slug="arch", content="# A\n\nJWT tokens.\n")
    await api.delete(f"/api/v1/documents/{status['document_id']}")
    resp = await api.post(
        SEARCH_URL, json={"query": "JWT", "mode": "hybrid_rerank", "top_k": 5}
    )
    assert resp.status_code == 200
    assert resp.json()["results"] == []


async def test_hybrid_rerank_empty_corpus(api) -> None:
    resp = await api.post(SEARCH_URL, json={"query": "nothing", "mode": "hybrid_rerank"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["results"] == []
    assert body["fallback_used"] is False


async def test_hybrid_rerank_top_k_bound_enforced(api) -> None:
    max_k = get_settings().SEARCH_MAX_TOP_K
    resp = await api.post(
        SEARCH_URL, json={"query": "JWT", "mode": "hybrid_rerank", "top_k": max_k + 1}
    )
    assert resp.status_code == 422


async def test_hybrid_rerank_fallback_flagged(api, monkeypatch) -> None:
    """Transient reranker failure → 200 with fallback_used=true and RRF ordering."""
    from app.rerankers.base import RerankTransientError
    from app.rerankers.fake import DeterministicFakeReranker

    await _ingest(api, slug="fb", content="# A\n\nJWT tokens here.\n")

    async def always_down(self, query, documents):  # noqa: ANN001
        raise RerankTransientError("429")

    monkeypatch.setattr(DeterministicFakeReranker, "rerank", always_down)

    resp = await api.post(SEARCH_URL, json={"query": "JWT", "mode": "hybrid_rerank"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback_used"] is True
    assert body["results"]
    assert all(r["fallback_used"] for r in body["results"])


async def test_hybrid_rerank_permanent_failure_is_500(api, monkeypatch) -> None:
    from app.rerankers.base import RerankPermanentError
    from app.rerankers.fake import DeterministicFakeReranker

    await _ingest(api, slug="perm", content="# A\n\nJWT tokens.\n")

    async def bad_key(self, query, documents):  # noqa: ANN001
        raise RerankPermanentError("bad key")

    monkeypatch.setattr(DeterministicFakeReranker, "rerank", bad_key)

    resp = await api.post(SEARCH_URL, json={"query": "JWT", "mode": "hybrid_rerank"})
    assert resp.status_code == 500
    assert resp.json()["error"]["code"] == "RERANK_PERMANENT"
    assert "Traceback" not in resp.text
