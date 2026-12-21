"""Unit tests for request ID handling."""

from __future__ import annotations

import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.middleware.request_context import RequestContextMiddleware


def _app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.get("/echo-id")
    async def echo_id() -> dict[str, str]:
        from app.middleware.request_context import get_request_id

        return {"request_id": get_request_id()}

    return app


def test_generated_request_id_in_response_header() -> None:
    client = TestClient(_app())
    resp = client.get("/echo-id")
    assert resp.status_code == 200
    request_id = resp.headers["X-Request-ID"]
    assert request_id
    # Generated IDs are hex UUIDs.
    assert uuid.UUID(request_id)
    assert resp.json() == {"request_id": request_id}


def test_valid_incoming_request_id_is_propagated() -> None:
    client = TestClient(_app())
    incoming = "req-abc-12345678"
    resp = client.get("/echo-id", headers={"X-Request-ID": incoming})
    assert resp.headers["X-Request-ID"] == incoming
    assert resp.json() == {"request_id": incoming}


def test_invalid_incoming_request_id_is_replaced() -> None:
    client = TestClient(_app())
    resp = client.get("/echo-id", headers={"X-Request-ID": "bad id with spaces and <>"})
    request_id = resp.headers["X-Request-ID"]
    assert request_id != "bad id with spaces and <>"
    assert uuid.UUID(request_id)
