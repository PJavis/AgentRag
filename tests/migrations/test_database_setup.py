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
    # Never "stamp head": that skips the migration which adds what the API left out.
    with pytest.raises(SystemExit, match="alembic stamp 2026112801.*alembic stamp 2026062501"):
        command.upgrade(Config("alembic.ini"), "head")


def _schema(engine) -> set[tuple]:
    """Columns with their defaults, indexes, constraints and extensions."""
    with engine.connect() as conn:
        return {tuple(row) for query in (
            "SELECT table_name, column_name, data_type, is_nullable, column_default"
            " FROM information_schema.columns WHERE table_schema = 'public'",
            "SELECT indexdef FROM pg_indexes WHERE schemaname = 'public'",
            "SELECT conrelid::regclass::text, pg_get_constraintdef(oid) FROM pg_constraint"
            " WHERE connamespace = 'public'::regnamespace",
            "SELECT extname FROM pg_extension",
        ) for row in conn.execute(text(query))}


@pytest.mark.parametrize("version", ["2026112801", "2026062501"])
def test_a_database_made_by_the_api_becomes_like_a_migrated_one(new_database, version):
    config = Config("alembic.ini")
    command.upgrade(config, "head")
    migrated = _schema(new_database)
    # What the API never created: its startup did not know the ontology table, and
    # the models did not name these indexes.
    with new_database.begin() as conn:
        for statement in (
            "DROP TABLE ontology_terms",
            "DROP EXTENSION pg_trgm",
            "DROP INDEX ix_documents_user_id, ix_conversations_user_id, ix_chat_messages_conversation_created,"
            " ix_event_log_user_created, ix_event_log_type_created, ix_event_log_target_id",
            "ALTER TABLE event_log ALTER created_at DROP NOT NULL, ALTER id DROP DEFAULT, ALTER payload DROP DEFAULT",
            "ALTER TABLE users ALTER is_admin DROP DEFAULT",
        ):
            conn.execute(text(statement))
        if version == "2026062501":  # an API from before that column
            conn.execute(text("ALTER TABLE documents DROP COLUMN source_bytes_sha"))
        conn.execute(text("UPDATE alembic_version SET version_num = :v"), {"v": version})
    command.upgrade(config, "head")
    assert _schema(new_database) == migrated


def test_migrations_build_the_tables_the_code_uses(new_database):
    # `alembic check` also protects live tables: the adapter and ontology tables
    # were unknown to it, so the next generated migration would have dropped them.
    config = Config("alembic.ini")
    command.upgrade(config, "head")
    command.check(config)
