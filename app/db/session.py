"""Async SQLAlchemy engine and session factory.

Uses the async APIs exclusively (create_async_engine + asyncpg).
No synchronous database access anywhere in the application runtime.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.core.config import Environment, get_settings


def create_engine() -> AsyncEngine:
    settings = get_settings()
    # Under tests each process spins up many short-lived engines (per-fixture).
    # NullPool closes every connection on check-in, so no idle connection from a
    # previous test can linger and deadlock the next test's TRUNCATE. Production
    # keeps the normal pooled engine.
    if settings.APP_ENV == Environment.TEST:
        return create_async_engine(settings.database_url, poolclass=NullPool)
    return create_async_engine(
        settings.database_url,
        pool_size=settings.DB_POOL_SIZE,
        max_overflow=settings.DB_MAX_OVERFLOW,
        pool_timeout=settings.DB_POOL_TIMEOUT,
        pool_pre_ping=True,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)


async def get_session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding an async session with proper cleanup."""
    session = session_factory()
    try:
        yield session
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


async def session_dependency(
    request: Request,
) -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding a session from the app's lifespan factory."""
    async for session in get_session(request.app.state.session_factory):
        yield session
