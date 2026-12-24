"""Deleting a notebook must not take documents that other notebooks still use."""
import uuid
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from src.agentrag.adapter.db import AdapterNote, AdapterNotebook, adapter_notebook_sources
from src.agentrag.adapter.routers import notebooks
from src.agentrag.database.models import Document, Project
from src.agentrag.services import document_service

pytestmark = pytest.mark.needs_postgres


@pytest.fixture
async def two_notebooks(db, monkeypatch):
    """`shared` is linked to notebooks a and b, `only_a` to a."""
    purged: list[str] = []

    async def _purge(refs):
        purged.extend(r.title for r in refs)

    monkeypatch.setattr(document_service, "search_index_answers", AsyncMock(return_value=True))
    monkeypatch.setattr(document_service, "purge_document_artifacts", _purge)
    ids = {k: uuid.uuid4() for k in ("a", "b", "shared", "only_a")}
    async with db() as s:
        project = Project(name="p")
        s.add_all([project, AdapterNotebook(id=ids["a"], name="A"), AdapterNotebook(id=ids["b"], name="B")])
        await s.flush()
        for name in ("shared", "only_a"):
            s.add(Document(id=ids[name], project_id=project.id, source_type="pdf",
                           source_id=f"{ids[name]}/x.pdf", title=name))
        await s.flush()
        for nb, doc in (("a", "shared"), ("b", "shared"), ("a", "only_a")):
            await s.execute(adapter_notebook_sources.insert().values(
                notebook_id=ids[nb], document_id=ids[doc]))
        await s.commit()
    return ids, purged


async def _documents(db, ids) -> set[str]:
    async with db() as s:
        rows = await s.execute(select(Document.title).where(Document.id.in_([ids["shared"], ids["only_a"]])))
        return set(rows.scalars())


async def test_preview_counts_exclusive_and_shared_separately(db, two_notebooks):
    ids, _ = two_notebooks
    assert await notebooks.delete_preview(str(ids["a"])) == {
        "source_count": 2, "exclusive_source_count": 1, "shared_source_count": 1, "note_count": 0,
    }


async def test_preview_counts_the_notes_and_the_delete_keeps_them(db, two_notebooks):
    """The dialog said "No notes to delete" for every notebook."""
    ids, _ = two_notebooks
    async with db() as s:
        notes = [AdapterNote(notebook_id=ids[nb], title=nb) for nb in ("a", "a", "b")]
        s.add_all(notes)
        await s.commit()
    assert (await notebooks.delete_preview(str(ids["a"])))["note_count"] == 2
    await notebooks.delete_notebook(str(ids["a"]), delete_exclusive_sources=True)
    async with db() as s:
        kept = [(await s.get(AdapterNote, n.id)).notebook_id for n in notes]
    assert kept == [None, None, ids["b"]]


async def test_delete_exclusive_sources_keeps_the_shared_document(db, two_notebooks):
    ids, purged = two_notebooks
    await notebooks.delete_notebook(str(ids["a"]), delete_exclusive_sources=True)

    assert await _documents(db, ids) == {"shared"}
    assert purged == ["only_a"]
    async with db() as s:
        links = (await s.execute(select(adapter_notebook_sources.c.notebook_id).where(
            adapter_notebook_sources.c.document_id == ids["shared"]))).scalars().all()
    assert links == [ids["b"]]


async def test_plain_delete_removes_no_document(db, two_notebooks):
    ids, purged = two_notebooks
    await notebooks.delete_notebook(str(ids["a"]))
    assert await _documents(db, ids) == {"shared", "only_a"}
    assert purged == []
