# migrations/env.py
import sys
import os
from pathlib import Path

# Thêm thư mục gốc dự án vào sys.path
project_root = Path(__file__).resolve().parents[1]  # lên 1 cấp từ migrations/
sys.path.insert(0, str(project_root))

import asyncio
from logging.config import fileConfig

from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy import pool

from alembic import context

# Alembic Config object
config = context.config

# Setup logging từ alembic.ini
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Every module with tables has to be imported here: a table that Base does not know
# looks deleted to `alembic revision --autogenerate`, which then writes a DROP TABLE.
import src.agentrag.adapter.db  # noqa: F401
import src.agentrag.database.models  # noqa: F401
import src.agentrag.ontology.models  # noqa: F401
from src.agentrag.config import settings
from src.agentrag.database import Base

target_metadata = Base.metadata

def run_migrations_offline() -> None:
    url = settings.DATABASE_URL
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations_online() -> None:
    """Run migrations in 'online' mode - dùng sync engine cho Alembic CLI"""
    from sqlalchemy import create_engine, inspect  # import sync engine

    connectable = create_engine(
        settings.DATABASE_URL,
        poolclass=pool.NullPool,
    )

    # On a connection of its own: a query on the one below would open a transaction
    # that alembic does not commit, and every migration would be rolled back.
    tables = inspect(connectable).get_table_names()
    stamping = getattr(config.cmd_opts, "cmd", None) and config.cmd_opts.cmd[0].__name__ == "stamp"
    if "documents" in tables and "alembic_version" not in tables and not stamping:
        raise SystemExit(
            "The tables of this database were created by the API, so its version is unknown. "
            "Tell alembic once: `alembic stamp head` when documents.source_bytes_sha exists, "
            "else `alembic stamp 2026062501`. Then run this again. "
            "See docs/DEPLOY-RUNBOOK.md, section 3."
        )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    do_run_migrations_online()
