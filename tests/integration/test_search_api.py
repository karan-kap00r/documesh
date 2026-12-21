"""Search endpoint integration tests (HTTP contract).

Drives the full Step 5 flow through the real API surface:

    POST /api/v1/documents → worker → POST /api/v1/search → results

The fake provider makes the query/chunk vector relationship deterministic, so
result content and ordering are asserted exactly.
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
    """The exact provider the API uses, so query and chunk vectors share a space."""
    return EmbeddingService(
        create_embedding_provider(get_settings()),
        batch_size=get_settings().EMBEDDING_BATCH_SIZE,
    )


async def _ingest(api, **overrides: object) -> dict:
    """POST a document then advance the worker; return the job status body."""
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
            sf,
            poll_interval=0.01,
            processing_timeout=60,
            recovery_interval=0.0,
            embedder=_embedder(),
        )
        for _ in range(50):
            status = (await api.get(f"/api/v1/ingestion-jobs/{job['job_id']}")).json()
            if status["status"] in ("COMPLETED", "FAILED"):
                break
            claimed = await worker._claim_one()
            if claimed is not None:
                await worker._process(claimed[0])
    finally:
        await engine.dispose()

    status = (await api.get(f"/api/v1/ingestion-jobs/{job['job_id']}")).json()
    assert status["status"] == "COMPLETED", status
    return status


async def _first_chunk_content(api, document_id: int) -> str:
    chunks = (await api.get(f"/api/v1/documents/{document_id}/chunks")).json()
    return chunks["items"][0]["content"]


async def test_end_to_end_search(api) -> None:
    status = await _ingest(api)
    content = await _first_chunk_content(api, status["document_id"])

    resp = await api.post(
        SEARCH_URL, json={"query": content, "top_k": 5, "mode": "semantic"}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert body["query"] == content
    assert body["mode"] == "semantic"
    assert body["results"], "expected at least one result"
    top = body["results"][0]
    assert top["content"] == content
    assert top["document_id"] == status["document_id"]
    assert top["document_version_id"] == status["document_version_id"]
    assert top["score"] == pytest.approx(1.0, abs=1e-6)
    # Response shape matches the documented contract exactly.
    assert set(top) == {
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


async def test_default_top_k_applied_when_omitted(api) -> None:
    await _ingest(api)
    resp = await api.post(SEARCH_URL, json={"query": "networking"})
    assert resp.status_code == 200
    assert len(resp.json()["results"]) <= get_settings().SEARCH_DEFAULT_TOP_K


async def test_empty_query_rejected(api) -> None:
    resp = await api.post(SEARCH_URL, json={"query": ""})
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_whitespace_query_rejected(api) -> None:
    resp = await api.post(SEARCH_URL, json={"query": "    "})
    assert resp.status_code == 422


async def test_top_k_zero_rejected(api) -> None:
    resp = await api.post(SEARCH_URL, json={"query": "auth", "top_k": 0})
    assert resp.status_code == 422


async def test_top_k_above_max_rejected(api) -> None:
    max_k = get_settings().SEARCH_MAX_TOP_K
    resp = await api.post(SEARCH_URL, json={"query": "auth", "top_k": max_k + 1})
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_top_k_exactly_max_accepted(api) -> None:
    await _ingest(api)
    max_k = get_settings().SEARCH_MAX_TOP_K
    resp = await api.post(SEARCH_URL, json={"query": "networking", "top_k": max_k})
    assert resp.status_code == 200


async def test_no_results_returns_empty_list(api) -> None:
    resp = await api.post(SEARCH_URL, json={"query": "nothing has been ingested yet"})
    assert resp.status_code == 200
    assert resp.json()["results"] == []


async def test_archived_document_excluded_end_to_end(api) -> None:
    status = await _ingest(api, slug="archive-search")
    content = await _first_chunk_content(api, status["document_id"])

    # Visible before archiving.
    before = await api.post(SEARCH_URL, json={"query": content, "top_k": 5})
    assert before.json()["results"]

    await api.delete(f"/api/v1/documents/{status['document_id']}")

    after = await api.post(SEARCH_URL, json={"query": content, "top_k": 5})
    assert after.status_code == 200
    assert after.json()["results"] == []


async def test_document_filter_end_to_end(api) -> None:
    a = await _ingest(api, slug="filter-a")
    b = await _ingest(api, slug="filter-b", content="# Queues\n\nMessages are durable.\n")
    content_b = await _first_chunk_content(api, b["document_id"])

    resp = await api.post(
        SEARCH_URL,
        json={
            "query": content_b,
            "top_k": 10,
            "document_ids": [a["document_id"]],
        },
    )
    assert resp.status_code == 200
    returned = {r["document_id"] for r in resp.json()["results"]}
    assert returned <= {a["document_id"]}


async def test_provider_failure_returns_500_without_internals(api, monkeypatch) -> None:
    from app.embeddings.base import EmbeddingTransientError
    from app.embeddings.service import EmbeddingService

    async def boom(self, texts):  # noqa: ANN001
        raise EmbeddingTransientError("upstream 503")

    monkeypatch.setattr(EmbeddingService, "embed_texts", boom)

    resp = await api.post(SEARCH_URL, json={"query": "auth"})
    assert resp.status_code == 500
    body = resp.json()
    assert body["error"]["code"] == "EMBEDDING_TRANSIENT"
    # No SQL or traceback leaks to the client.
    assert "Traceback" not in resp.text
    assert "SELECT" not in resp.text


async def test_search_route_is_registered(api) -> None:
    # The endpoint exists and rejects a missing body rather than 404/405.
    resp = await api.post(SEARCH_URL, json={})
    assert resp.status_code == 422
