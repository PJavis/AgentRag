"""Tables come from the migrations, so a database always knows its version."""
from __future__ import annotations

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import create_async_engine

from src.agentrag import database
from src.agentrag.adapter.db import create_adapter_tables
from src.agentrag.config import settings

pytestmark = pytest.mark.needs_postgres


@pytest.fixture
def new_database(monkeypatch):
    """An empty database, and `settings` pointing at it."""
    server = create_engine(settings.DATABASE_URL, isolation_level="AUTOCOMMIT")
    name = f"{settings.POSTGRES_DB}_new"
    with server.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    monkeypatch.setattr(settings, "POSTGRES_DB", name)
    yield create_engine(settings.DATABASE_URL)
    with server.connect() as conn:
        conn.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
    server.dispose()


async def test_the_api_does_not_create_the_tables_of_an_empty_database(new_database, monkeypatch):
    # Tables made by the API have no version, so the first migration would fail
    # with "table already exists".
    engine = create_async_engine(settings.DATABASE_URL)
    monkeypatch.setattr(database, "engine", engine)
    try:
        with pytest.raises(RuntimeError, match="make migrate"):
            await create_adapter_tables()
    finally:
        await engine.dispose()


def test_a_database_without_a_version_is_explained(new_database):
    with new_database.begin() as conn:
        conn.execute(text("CREATE TABLE documents (id int)"))
    with pytest.raises(SystemExit, match="alembic stamp"):
        command.upgrade(Config("alembic.ini"), "head")


def test_migrations_build_the_tables_the_code_uses(new_database):
    # `alembic check` also protects live tables: the adapter and ontology tables
    # were unknown to it, so the next generated migration would have dropped them.
    config = Config("alembic.ini")
    command.upgrade(config, "head")
    command.check(config)
