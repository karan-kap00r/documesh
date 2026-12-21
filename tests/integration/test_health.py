"""Health and readiness integration tests (run against Dockerized PostgreSQL)."""

from __future__ import annotations

import httpx
import pytest

pytestmark = pytest.mark.asyncio


async def test_health_returns_ok(client: httpx.AsyncClient) -> None:
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "service": "documesh"}


async def test_ready_returns_ready_when_database_reachable(
    client: httpx.AsyncClient,
) -> None:
    resp = await client.get("/ready")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ready", "database": "available"}


async def test_ready_fails_when_database_unreachable() -> None:
    """Point the app at a dead host; readiness must report not_ready, not crash."""
    import os

    from app.core import config as config_module
    from app.main import create_app

    os.environ["DATABASE_URL"] = "postgresql+asyncpg://u:p@no-such-host.invalid:5432/db"
    config_module.get_settings.cache_clear()
    try:
        app = create_app()
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as c:
            resp = await c.get("/ready")
        assert resp.status_code == 503
        assert resp.json() == {"status": "not_ready", "database": "unavailable"}
    finally:
        config_module.get_settings.cache_clear()
        os.environ.pop("DATABASE_URL", None)
