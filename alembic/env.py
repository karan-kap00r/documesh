"""Alembic environment wired to the application's async database settings."""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from sqlalchemy.engine import Connection

from alembic import context
from app.core.config import get_settings
from app.db.base import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _sync_url() -> str:
    """Sync URL for offline mode / autogenerate rendering (uses psycopg)."""
    url = get_settings().database_url
    if url.startswith("postgresql+asyncpg://"):
        url = url.replace("postgresql+asyncpg://", "postgresql+psycopg://", 1)
    return url


def run_migrations_offline() -> None:
    context.configure(
        url=_sync_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    """Run migrations in the current event loop using the app's async engine."""
    connectable = getattr(context.config, "attributes", {}).get("async_engine")
    if connectable is None:
        from sqlalchemy.ext.asyncio import async_engine_from_config

        configuration = config.get_section(config.config_ini_section, {})
        # The async engine must use the asyncpg URL from application settings.
        configuration["sqlalchemy.url"] = get_settings().database_url
        connectable = async_engine_from_config(
            configuration, prefix="sqlalchemy.", poolclass=None
        )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)


if context.is_offline_mode():
    run_migrations_offline()
else:
    # NOTE: Alembic loads env.py via importlib, so __name__ is never
    # "__main__" here — migrations must run unconditionally in online mode.
    # Programmatic invocation (tests) runs command.upgrade in a worker thread
    # via asyncio.to_thread, so no event loop is active when this executes.
    asyncio.run(run_migrations_online())
