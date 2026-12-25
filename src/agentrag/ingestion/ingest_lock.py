"""One ingest per file at a time, across the api, the workers and the scripts.

A Postgres advisory lock that belongs to a connection of its own. Postgres drops it when
that connection ends, so it never outlives the process that holds it.
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from src.agentrag.config import settings

# NullPool: the connection is closed after use, never handed on with the lock still on it.
# Autocommit: an ingest can take an hour, and must not keep a transaction open that long.
_engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool, isolation_level="AUTOCOMMIT")


@asynccontextmanager
async def ingest_lock(source_id: str, *, wait: bool = True) -> AsyncIterator[bool]:
    """Hold the lock of one file. With wait=False, False when somebody else holds it."""
    key = func.hashtextextended(f"ingest:{source_id}", 0)
    async with _engine.connect() as connection:
        if wait:
            await connection.execute(select(func.pg_advisory_lock(key)))
            yield True
        else:
            yield await connection.scalar(select(func.pg_try_advisory_lock(key)))
