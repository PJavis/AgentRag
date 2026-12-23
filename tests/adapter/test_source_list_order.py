"""The list of sources loads in pages, so its order has to be complete and the
same on every request."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src.agentrag.adapter.db import AdapterNotebook, adapter_notebook_sources
from src.agentrag.adapter.routers.sources import list_sources
from src.agentrag.database.models import Document, Project

pytestmark = pytest.mark.needs_postgres
NOW = datetime.now(timezone.utc)


async def _notebook(db, *docs: dict) -> str:
    async with db() as session:
        project = Project(name=f"order-{uuid.uuid4()}")
        notebook = AdapterNotebook(name="order")
        session.add_all([project, notebook])
        await session.flush()
        for doc in docs:
            row = Document(project_id=project.id, source_type="pdf", source_id=str(uuid.uuid4()), **doc)
            session.add(row)
            await session.flush()
            await session.execute(
                adapter_notebook_sources.insert().values(notebook_id=notebook.id, document_id=row.id))
        await session.commit()
        return str(notebook.id)


async def test_a_source_that_was_never_changed_is_sorted_by_its_creation(db):
    notebook = await _notebook(
        db,
        {"title": "old, never changed", "created_at": NOW - timedelta(days=9)},
        {"title": "changed today", "created_at": NOW - timedelta(days=30), "updated_at": NOW},
    )
    listed = await list_sources(notebook, sort_by="updated")
    assert [s["title"] for s in listed] == ["changed today", "old, never changed"]


async def test_pages_neither_repeat_nor_drop_sources_of_the_same_moment(db):
    notebook = await _notebook(db, *({"title": f"{n}", "created_at": NOW, "updated_at": NOW} for n in range(7)))
    ids = [s["id"] for page in (0, 3, 6) for s in await list_sources(notebook, limit=3, offset=page, sort_by="updated")]
    assert ids == sorted(ids, key=uuid.UUID) and len(set(ids)) == 7
