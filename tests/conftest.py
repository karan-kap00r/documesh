"""Shared pytest fixtures.

Test isolation strategy: integration tests use a dedicated `documesh_test`
database inside the same Dockerized PostgreSQL container (created by the
postgres initdb script on first volume initialization). The app is built with
create_app() against that test database, never the developer's dev database,
and APP_ENV=test is forced so production configuration can't be mutated.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator

os.environ["APP_ENV"] = "test"


def _test_database_url() -> str:
    return os.environ.get(
        "TEST_DATABASE_URL",
        "postgresql+asyncpg://documesh:documesh@postgres:5432/documesh_test",
    )


# Force every component (app engine, per-test engines, Alembic) onto the SAME test
# database for the whole process. This OVERRIDES any DATABASE_URL the container
# environment provides — otherwise a compose-injected dev URL would win and the
# app lifespan engine would hit the un-migrated dev schema.
os.environ["DATABASE_URL"] = _test_database_url()

import httpx  # noqa: E402
import pytest  # noqa: E402
from alembic.config import Config  # noqa: E402
from sqlalchemy import text  # noqa: E402

from alembic import command  # noqa: E402
from app.db.session import create_engine, create_session_factory  # noqa: E402
from app.main import create_app  # noqa: E402


def _test_database_url() -> str:
    return os.environ[
        "DATABASE_URL"
    ]


@pytest.fixture(scope="session", autouse=True)
async def migrated_test_database() -> AsyncIterator[None]:
    """Apply migrations to the dedicated test database once per session.

    Alembic's env.py runs its own event loop; run it in a worker thread so it
    doesn't collide with pytest-asyncio's loop. ``DATABASE_URL`` is already
    pinned to the test database at import time (see above).
    """
    from app.core import config as config_module

    config_module.get_settings.cache_clear()
    try:
        alembic_cfg = Config("alembic.ini")
        await asyncio.to_thread(command.upgrade, alembic_cfg, "head")
        yield
    finally:
        config_module.get_settings.cache_clear()


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    app = create_app()
    # httpx.ASGITransport does not trigger FastAPI lifespan; enter it manually
    # so app.state (engine, session_factory) is initialized.
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as async_client:
        yield async_client


@pytest.fixture
async def test_session_factory():
    engine = create_engine()
    try:
        yield create_session_factory(engine)
    finally:
        await engine.dispose()


SAMPLE_MARKDOWN = """# Docker Networking

## Bridge Networks

Containers on a user-defined bridge resolve each other by name.

```yaml
services:
  postgres:
    image: pgvector/pgvector:0.8.0-pg16
```
"""


def document_payload(**overrides: object) -> dict:
    payload: dict = {
        "title": "Docker Networking",
        "slug": "docker-networking",
        "technology": "docker",
        "document_type": "DOCUMENTATION",
        "source_type": "MANUAL",
        "source_uri": "docs/docker/networking.md",
        "content_format": "markdown",
        "content": SAMPLE_MARKDOWN,
        "metadata": {},
    }
    payload.update(overrides)
    return payload


@pytest.fixture(autouse=True)
async def clean_domain_tables():
    """Truncate domain tables between tests for full isolation.

    A previous test can leave a connection *idle in transaction* (e.g. a worker
    or app-lifespan engine that was not fully drained). ``TRUNCATE`` then needs
    ACCESS EXCLUSIVE locks on all four tables and can deadlock against that
    connection. Terminating stray idle-in-transaction backends first removes the
    only lock holders that no live test can rely on, making the truncate
    deterministic without depending on test ordering.
    """
    engine = create_engine()
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = current_database() "
                    "AND pid <> pg_backend_pid() "
                    "AND state IN ('idle in transaction', 'idle in transaction (aborted)')"
                )
            )
            await conn.execute(
                text(
                    "TRUNCATE ingestion_jobs, chunks, document_versions, documents "
                    "RESTART IDENTITY CASCADE"
                )
            )
    finally:
        await engine.dispose()
    yield


@pytest.fixture
async def api(client: httpx.AsyncClient):
    """Thin helper around the HTTP client for document API tests."""

    class _API:
        def __init__(self, c: httpx.AsyncClient) -> None:
            self.client = c

        async def post(self, path: str, json: object = None) -> httpx.Response:
            return await self.client.post(path, json=json)

        async def get(self, path: str) -> httpx.Response:
            return await self.client.get(path)

        async def delete(self, path: str) -> httpx.Response:
            return await self.client.delete(path)

    return _API(client)
