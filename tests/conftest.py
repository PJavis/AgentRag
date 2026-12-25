"""Keep the test suite away from a developer's running stack.

The defaults in config.py point at the local app (Postgres `rag`, Valkey on
6379), so running the tests next to a live stack used to delete the stored LLM
cost history and leave rows in the app's own database.

- Valkey: switched off. Code under test falls back to its in-process path.
- Elasticsearch: pointed at a closed port, so a purge in a test cannot delete
  the app's segments.
- Postgres: tests use `<POSTGRES_DB>_test`, never the app's database. Create it
  with `make test-db`.

CI runs against throwaway services and keeps its own addresses.
"""
from __future__ import annotations

import os

# No test downloads a model: huggingface_hub reads this when it is imported.
os.environ["HF_HUB_OFFLINE"] = "1"

import pytest

from src.agentrag.config import settings

settings.REDIS_URL = None
settings.JWT_SECRET = "test-only-jwt-secret-0123456789abcdef"  # else one is written to .cache/

_IN_CI = bool(os.environ.get("CI"))
if not _IN_CI:
    settings.ELASTICSEARCH_URL = "http://127.0.0.1:1"
    if not settings.POSTGRES_DB.endswith("_test"):
        settings.POSTGRES_DB = f"{settings.POSTGRES_DB}_test"


def _postgres_error() -> str | None:
    from sqlalchemy import create_engine, text

    try:
        engine = create_engine(settings.DATABASE_URL, connect_args={"connect_timeout": 3})
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1 FROM documents LIMIT 1"))
        finally:
            engine.dispose()
    except Exception as exc:  # noqa: BLE001 — any failure means "cannot use it"
        return type(exc).__name__
    return None


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "needs_postgres: uses the test database; skipped when it is missing (never skipped in CI)",
    )


def pytest_collection_modifyitems(items):
    marked = [i for i in items if i.get_closest_marker("needs_postgres")]
    if not marked or _IN_CI:
        return
    error = _postgres_error()
    if error is None:
        return
    skip = pytest.mark.skip(
        reason=f"test database {settings.POSTGRES_DB!r} not usable ({error}); run `make test-db`"
    )
    for item in marked:
        item.add_marker(skip)


@pytest.fixture
async def db():
    """Session factory on the test database. Pooled connections belong to one
    event loop and every test has its own, so they are dropped afterwards."""
    from src.agentrag.database import AsyncSessionLocal, engine

    yield AsyncSessionLocal
    await engine.dispose()
