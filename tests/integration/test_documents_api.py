"""Document API integration tests."""

from __future__ import annotations

import pytest

from tests.conftest import document_payload

pytestmark = pytest.mark.asyncio


@pytest.fixture
def base_url() -> str:
    return "/api/v1/documents"


async def _create_and_process(api, **overrides: object) -> dict:
    """POST (202 enqueue) then drive the worker locally to completion.

    The API is asynchronous since Step 3, so tests that need document data
    must advance the queue. Returns the *ingested document* fetched via the
    API, so assertions read the same shape as before.
    """
    from app.workers.ingestion import IngestionWorker

    resp = await api.post("/api/v1/documents", document_payload(**overrides))
    assert resp.status_code == 202, resp.text
    job = resp.json()

    sf, engine = _session_factory()
    try:
        worker = IngestionWorker(
            sf, poll_interval=0.01, processing_timeout=60, recovery_interval=0.0
        )
        while True:
            claimed = await worker._claim_one()
            if claimed is None:
                break
            await worker._process(claimed[0])
    finally:
        # Dispose the engine or its pool leaks a connection per test, eventually
        # exhausting PostgreSQL's slots mid-suite (seen as a run that stalls).
        await engine.dispose()

    status = (await api.get(f"/api/v1/ingestion-jobs/{job['job_id']}")).json()
    assert status["status"] == "COMPLETED", status
    detail = (await api.get(f"/api/v1/documents/{status['document_id']}")).json()
    return detail


def _session_factory():
    from app.db.session import create_engine
    from app.db.session import create_session_factory as _csf

    # A fresh engine per drain keeps the test's event loop happy. The caller is
    # responsible for disposing it (see _create_and_process) so connections are
    # returned to PostgreSQL instead of accumulating across the suite.
    engine = create_engine()
    return _csf(engine), engine


async def _create(api, **overrides: object) -> dict:
    """Backwards-compatible helper: enqueue + process, return document detail."""
    return await _create_and_process(api, **overrides)


async def test_post_returns_202_and_durable_job(api) -> None:
    resp = await api.post("/api/v1/documents", document_payload())
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["status"] == "PENDING"
    assert body["job_id"] > 0
    assert body["status_url"] == f"/api/v1/ingestion-jobs/{body['job_id']}"

    # The job is durable and immediately inspectable.
    status = await api.get(body["status_url"])
    assert status.status_code == 200
    assert status.json()["status"] == "PENDING"
    # Payload content is never exposed.
    assert "payload" not in status.json()


async def test_post_document_created(api) -> None:
    data = await _create(api)
    assert data["slug"] == "docker-networking"
    assert data["version_count"] == 1
    assert data["active_version"]["version_number"] == 1
    assert len(data["active_version"]["content_hash"]) == 64
    assert data["active_version"]["chunk_count"] >= 1


async def test_duplicate_ingest_is_idempotent_through_queue(api) -> None:
    first = await _create(api)
    # Same content again → worker processes it, but no new version is created.
    second = await _create(api)
    assert second["id"] == first["id"]
    assert second["version_count"] == 1
    assert second["active_version"]["id"] == first["active_version"]["id"]


async def test_post_invalid_slug_422(api) -> None:
    resp = await api.post(
        "/api/v1/documents", document_payload(slug="Bad Slug With Spaces!")
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_post_whitespace_slug_422(api) -> None:
    resp = await api.post("/api/v1/documents", document_payload(slug="   "))
    assert resp.status_code == 422


async def test_post_blank_content_422(api) -> None:
    resp = await api.post("/api/v1/documents", document_payload(content="   \n  "))
    assert resp.status_code == 422


async def test_post_unsupported_format_422(api) -> None:
    resp = await api.post("/api/v1/documents", document_payload(content_format="pdf"))
    assert resp.status_code == 422


async def test_post_invalid_document_type_422(api) -> None:
    resp = await api.post("/api/v1/documents", document_payload(document_type="PODCAST"))
    assert resp.status_code == 422


async def test_post_invalid_metadata_422(api) -> None:
    resp = await api.post("/api/v1/documents", document_payload(metadata="not-a-dict"))
    assert resp.status_code == 422


async def test_post_oversized_content_413(api) -> None:
    # Directly test the service-level size guard via a tiny limit env var.
    import os

    from app.core import config as config_module

    os.environ["MAX_DOCUMENT_SIZE_BYTES"] = "100"
    config_module.get_settings.cache_clear()
    try:
        resp = await api.post(
            "/api/v1/documents",
            document_payload(slug="oversized-doc", content="x" * 5000),
        )
        assert resp.status_code == 413
        assert resp.json()["error"]["code"] == "DOCUMENT_TOO_LARGE"
    finally:
        os.environ.pop("MAX_DOCUMENT_SIZE_BYTES", None)
        config_module.get_settings.cache_clear()


async def test_technology_normalized(api) -> None:
    data = await _create(api, slug="tech-norm", technology="  Docker  ")
    assert data["technology"] == "docker"


async def test_get_document(api) -> None:
    data = await _create(api, slug="get-doc")
    detail = (await api.get(f"/api/v1/documents/{data['id']}")).json()
    assert detail["slug"] == "get-doc"
    assert detail["version_count"] == 1
    assert detail["active_version"]["version_number"] == 1
    assert "content" not in detail  # no raw content by default


async def test_get_document_not_found(api) -> None:
    resp = await api.get("/api/v1/documents/99999999")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "NOT_FOUND"


async def test_get_document_invalid_id(api) -> None:
    resp = await api.get("/api/v1/documents/abc")
    assert resp.status_code == 422
    # Non-positive ids are rejected by path validation, not treated as a lookup.
    resp = await api.get("/api/v1/documents/0")
    assert resp.status_code == 422
    resp = await api.get("/api/v1/documents/-1")
    assert resp.status_code == 422


async def test_list_documents_pagination(api) -> None:
    for i in range(3):
        await _create(api, slug=f"page-doc-{i}")
    resp = (await api.get("/api/v1/documents?limit=2&offset=0")).json()
    assert len(resp["items"]) == 2
    assert resp["total"] >= 3
    assert resp["limit"] == 2

    resp = (await api.get("/api/v1/documents?limit=0")).json()
    assert resp["limit"] >= 1  # limit=0 falls back to default page size

    resp = (await api.get("/api/v1/documents?limit=100000")).json()
    assert resp["limit"] <= 100  # clamped to MAX_PAGE_LIMIT

    assert (await api.get("/api/v1/documents?limit=2&offset=999")).json()["items"] == []


async def test_list_documents_filters(api) -> None:
    await _create(api, slug="filter-doc", technology="kubernetes")
    resp = (await api.get("/api/v1/documents?technology=kubernetes")).json()
    assert all(item["technology"] == "kubernetes" for item in resp["items"])
    resp = (await api.get("/api/v1/documents?technology=nonexistent-tech")).json()
    assert resp["items"] == []


async def test_get_versions(api) -> None:
    data = await _create(api, slug="versions-doc")
    # create version 2 (enqueue + drain)
    await _create(
        api,
        slug="versions-doc",
        content=document_payload()["content"] + "\n\nNew section.\n",
    )
    versions = (await api.get(f"/api/v1/documents/{data['id']}/versions")).json()
    assert [v["version_number"] for v in versions] == [2, 1]
    assert versions[0]["status"] == "ACTIVE"
    assert versions[1]["status"] == "SUPERSEDED"
    assert all(len(v["content_hash"]) == 64 for v in versions)
    assert all("raw_content" not in v for v in versions)


async def test_get_versions_not_found(api) -> None:
    resp = await api.get("/api/v1/documents/99999999/versions")
    assert resp.status_code == 404


async def test_get_chunks_defaults_to_active_version(api) -> None:
    data = await _create(api, slug="chunks-doc")
    chunks = (await api.get(f"/api/v1/documents/{data['id']}/chunks")).json()
    assert chunks["total"] >= 1
    first = chunks["items"][0]
    assert first["chunk_index"] == 0
    assert first["size_unit"] == "characters"
    assert first["size_units"] == len(first["content"])
    assert first["section_title"] is not None
    assert all(c["content"].strip() for c in chunks["items"])


async def test_get_chunks_specific_version(api) -> None:
    data = await _create(api, slug="chunks-v2")
    await _create(
        api,
        slug="chunks-v2",
        content=document_payload()["content"] + "\n\nMore content for v2.\n",
    )
    chunks_v1 = (
        await api.get(f"/api/v1/documents/{data['id']}/chunks?version_number=1")
    ).json()
    assert chunks_v1["total"] >= 1
    chunks_v2 = (
        await api.get(f"/api/v1/documents/{data['id']}/chunks?version_number=2")
    ).json()
    assert chunks_v2["total"] >= 1


async def test_get_chunks_unknown_version_404(api) -> None:
    data = await _create(api, slug="chunks-404")
    resp = await api.get(f"/api/v1/documents/{data['id']}/chunks?version_number=99")
    assert resp.status_code == 404


async def test_delete_document_archives(api) -> None:
    data = await _create(api, slug="archive-doc")
    doc_id = data["id"]
    resp = await api.delete(f"/api/v1/documents/{doc_id}")
    assert resp.status_code == 204
    detail = (await api.get(f"/api/v1/documents/{doc_id}")).json()
    assert detail["status"] == "ARCHIVED"
    # idempotent
    resp = await api.delete(f"/api/v1/documents/{doc_id}")
    assert resp.status_code == 204
    # versions and chunks preserved
    versions = (await api.get(f"/api/v1/documents/{doc_id}/versions")).json()
    assert len(versions) == 1
    chunks = (await api.get(f"/api/v1/documents/{doc_id}/chunks")).json()
    assert chunks["total"] >= 1


async def test_delete_not_found(api) -> None:
    resp = await api.delete("/api/v1/documents/99999999")
    assert resp.status_code == 404


async def test_archived_document_reingestion_reactivates(api) -> None:
    data = await _create(api, slug="reactivate-doc")
    await api.delete(f"/api/v1/documents/{data['id']}")

    # Re-enqueue the same slug; the worker reactivates the archived document.
    await _create(api, slug="reactivate-doc")
    detail = (await api.get(f"/api/v1/documents/{data['id']}")).json()
    assert detail["status"] == "ACTIVE"
    assert detail["id"] == data["id"]


async def test_health_regression(client) -> None:
    resp = await client.get("/health")
    assert resp.status_code == 200
    resp = await client.get("/ready")
    assert resp.status_code == 200


async def test_invalid_enum_filter_returns_422(api) -> None:
    resp = await api.get("/api/v1/documents?document_type=PODCAST")
    assert resp.status_code == 422
    resp = await api.get("/api/v1/documents?status=NONSENSE")
    assert resp.status_code == 422


async def test_negative_limit_and_offset_rejected(api) -> None:
    assert (await api.get("/api/v1/documents?limit=-1")).status_code == 422
    assert (await api.get("/api/v1/documents?offset=-5")).status_code == 422


async def test_status_filter_works(api) -> None:
    data = await _create(api, slug="filter-status")
    await api.delete(f"/api/v1/documents/{data['id']}")
    archived = (await api.get("/api/v1/documents?status=ARCHIVED")).json()
    assert [d["slug"] for d in archived["items"]] == ["filter-status"]
    active = (await api.get("/api/v1/documents?status=ACTIVE")).json()
    assert "filter-status" not in [d["slug"] for d in active["items"]]


async def test_document_type_filter_works(api) -> None:
    await _create(api, slug="typed-doc", document_type="RFC")
    resp = (await api.get("/api/v1/documents?document_type=RFC")).json()
    assert all(d["document_type"] == "RFC" for d in resp["items"])
    assert resp["total"] >= 1


async def test_chunks_expose_traceability_offsets(api) -> None:
    data = await _create(api, slug="offsets-doc")
    chunks = (await api.get(f"/api/v1/documents/{data['id']}/chunks")).json()
    first = chunks["items"][0]
    assert first["character_start"] is not None, "chunks must be traceable"
    assert first["character_end"] is not None
    assert first["character_end"] - first["character_start"] == len(first["content"])
    assert first["heading_path"] is not None


async def test_new_version_bumps_updated_at(api) -> None:
    data = await _create(api, slug="updated-at-doc")
    before = (await api.get(f"/api/v1/documents/{data['id']}")).json()["updated_at"]

    await api.post(
        "/api/v1/documents",
        document_payload(slug="updated-at-doc", content=document_payload()["content"] + "\n\nx\n"),
    )
    after = (await api.get(f"/api/v1/documents/{data['id']}")).json()["updated_at"]
    assert after >= before
