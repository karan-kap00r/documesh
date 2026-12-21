"""Search API tests for Step 6 mode dispatch (HTTP contract).

Exercises the endpoint's ``mode`` switch (hybrid default / semantic / lexical),
the hybrid response shape (fusion score + per-retriever ranks) and failure
behaviour. Semantic-only Step 5 behaviour is covered in ``test_search_api.py``.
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
    settings = get_settings()
    return EmbeddingService(
        create_embedding_provider(settings), batch_size=settings.EMBEDDING_BATCH_SIZE
    )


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


async def _drain_until(sf, worker, job_id: int, api) -> None:
    """Process jobs until ``job_id`` reaches a terminal state (bounded)."""
    for _ in range(50):
        status = (await api.get(f"/api/v1/ingestion-jobs/{job_id}")).json()
        if status["status"] in ("COMPLETED", "FAILED"):
            return
        claimed = await worker._claim_one()
        if claimed is not None:
            await worker._process(claimed[0])


async def test_default_mode_is_hybrid(api) -> None:
    await _ingest(
        api, slug="jwt-doc", content="# Auth\n\nJWT access tokens authenticate requests.\n"
    )
    resp = await api.post(SEARCH_URL, json={"query": "JWT authentication"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["mode"] == "hybrid"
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
    assert item["mode"] == "hybrid"


async def test_explicit_semantic_mode(api) -> None:
    await _ingest(api, slug="sem-doc")
    resp = await api.post(SEARCH_URL, json={"query": "networking", "mode": "semantic"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "semantic"
    # semantic ranks are populated; lexical ranks are null in this mode
    for r in body["results"]:
        assert r["semantic_rank"] is None
        assert r["lexical_rank"] is None


async def test_explicit_lexical_mode(api) -> None:
    await _ingest(
        api, slug="jwt-doc", content="# Auth\n\nJWT access tokens are signed.\n"
    )
    resp = await api.post(SEARCH_URL, json={"query": "JWT", "mode": "lexical"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "lexical"
    assert body["results"]
    assert all("JWT" in r["content"] for r in body["results"])


async def test_invalid_mode_rejected(api) -> None:
    resp = await api.post(SEARCH_URL, json={"query": "auth", "mode": "magic"})
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_hybrid_top_k_bound_enforced(api) -> None:
    max_k = get_settings().SEARCH_MAX_TOP_K
    resp = await api.post(SEARCH_URL, json={"query": "auth", "top_k": max_k + 1})
    assert resp.status_code == 422


async def test_hybrid_archived_excluded_end_to_end(api) -> None:
    status = await _ingest(
        api, slug="arch-hybrid", content="# JWT\n\nJWT tokens authenticate requests.\n"
    )
    await api.delete(f"/api/v1/documents/{status['document_id']}")

    resp = await api.post(SEARCH_URL, json={"query": "JWT", "mode": "hybrid"})
    assert resp.status_code == 200
    assert resp.json()["results"] == []


async def test_hybrid_provider_failure_is_500(api, monkeypatch) -> None:
    from app.embeddings.base import EmbeddingTransientError

    async def boom(self, texts):  # noqa: ANN001
        raise EmbeddingTransientError("upstream down")

    monkeypatch.setattr(EmbeddingService, "embed_texts", boom)

    resp = await api.post(SEARCH_URL, json={"query": "auth", "mode": "hybrid"})
    assert resp.status_code == 500
    assert resp.json()["error"]["code"] == "EMBEDDING_TRANSIENT"
    assert "Traceback" not in resp.text


async def test_lexical_mode_survives_provider_failure(api, monkeypatch) -> None:
    """Lexical mode does not embed, so a broken provider must not affect it."""
    from app.embeddings.base import EmbeddingTransientError

    await _ingest(api, slug="lex-doc", content="# JWT\n\nJWT here.\n")

    async def boom(self, texts):  # noqa: ANN001
        raise EmbeddingTransientError("upstream down")

    monkeypatch.setattr(EmbeddingService, "embed_texts", boom)

    resp = await api.post(SEARCH_URL, json={"query": "JWT", "mode": "lexical"})
    assert resp.status_code == 200
    assert resp.json()["results"]
