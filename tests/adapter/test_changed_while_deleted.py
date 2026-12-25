"""A delete is open for as long as the search index takes, seconds when that is busy. Its
source can still be read in that time. Whoever changed the source, or the notebook, just then
ended in a bare 500: the row was gone when the change was written."""
from __future__ import annotations

import asyncio
import uuid

import pytest
from sqlalchemy import delete, select

from src.agentrag.adapter.db import AdapterNotebook, AdapterSourceInsight, AdapterTransformation
from src.agentrag.adapter.routers import sources, transformations
from src.agentrag.database.models import Document
from src.agentrag.services.document_service import delete_document, delete_documents_in_session
from tests.adapter.test_failed_uploads import ui  # noqa: F401
from tests.adapter.test_notebook_links import _file, _upload, notebook  # noqa: F401
from tests.locks import somebody_waits_for
from tests.services.test_reingest_in_place import FakeES, ingest  # noqa: F401

pytestmark = pytest.mark.needs_postgres


@pytest.fixture
def renaming(monkeypatch):
    """The search index is told a new name. It takes until `renaming` is set."""
    done = asyncio.Event()
    done.set()

    async def rename_document(*_a):
        await done.wait()

    monkeypatch.setattr(FakeES, "rename_document", rename_document, raising=False)
    return done


@pytest.mark.parametrize("deleted", [True, False])
@pytest.mark.parametrize("change", ["rename", "retry", "rename the notebook"])
async def test_a_change_waits_for_the_end_of_a_delete(ui, db, notebook, renaming, change, deleted):  # noqa: F811
    async with ui, db() as s:
        source = (await _upload(ui, *_file(), [notebook])).json()["id"]
        doc = await s.get(Document, uuid.UUID(source))
        doc.graph_status = "failed"  # else there is nothing to retry
        await s.commit()
        if change == "rename the notebook":
            await s.execute(delete(AdapterNotebook).where(AdapterNotebook.id == uuid.UUID(notebook)))
        else:
            await delete_documents_in_session(s, [doc.id])
        changing = asyncio.create_task({
            "rename": lambda: ui.put(f"/sources/{source}", json={"title": "Phác đồ 2026"}),
            "retry": lambda: ui.post(f"/sources/{source}/retry"),
            "rename the notebook": lambda: ui.put(f"/notebooks/{notebook}", json={"name": "Tim mạch"}),
        }[change]())
        await somebody_waits_for(s)
        await (s.commit() if deleted else s.rollback())
        assert (await changing).status_code == (404 if deleted else 200)


async def test_a_delete_waits_for_a_rename(ui, db, renaming):  # noqa: F811
    """Both change the same passages. The index lets only one of them do so at a time."""
    async with ui:
        source = (await _upload(ui, *_file(), [])).json()["id"]
        renaming.clear()
        rename = asyncio.create_task(ui.put(f"/sources/{source}", json={"title": "Phác đồ 2026"}))
        await asyncio.sleep(0.2)
        deleting = asyncio.create_task(delete_document(uuid.UUID(source)))
        await asyncio.sleep(0.2)
        assert not deleting.done()
        renaming.set()
        assert (await rename).json()["title"] == "Phác đồ 2026"
        assert (await deleting)["title"] == "Phác đồ 2026"
        assert (await ui.get(f"/sources/{source}")).status_code == 404


async def test_a_file_that_is_here_is_not_deleted_while_it_is_linked(ui, db, notebook, monkeypatch):  # noqa: F811
    """The upload found the source, somebody deleted it, and the link to it failed."""
    link, deletes = sources.link_to_notebooks, []

    async def link_later(session, document_id, notebooks):
        if not deletes:
            deletes.append(asyncio.create_task(delete_document(document_id)))
            await asyncio.sleep(0.3)
        return await link(session, document_id, notebooks)

    file = _file()
    async with ui:
        source = (await _upload(ui, *file, [])).json()["id"]
        monkeypatch.setattr(sources, "link_to_notebooks", link_later)
        sent = (await _upload(ui, *file, [notebook])).json()
        assert (sent["id"], sent["deduplicated"], sent["notebooks"]) == (source, True, [notebook])
        assert await deletes[0]
        assert (await _upload(ui, *file, [notebook])).json()["id"] != source
    async with db() as s:
        assert await s.get(Document, uuid.UUID(source)) is None


async def test_a_result_for_a_source_that_is_gone_is_only_shown(ui, db, monkeypatch):  # noqa: F811
    """The model took a minute, and the source was deleted meanwhile."""
    async with db() as s:
        transformation = AdapterTransformation(name=f"tom-tat-{uuid.uuid4()}", title="Tóm tắt", prompt="Tóm tắt")
        s.add(transformation)
        await s.commit()
    asked = {"transformation_id": str(transformation.id)}

    class _Gateway:
        async def text_response(self, **_kw):
            if "source_id" in asked:
                await delete_document(uuid.UUID(asked["source_id"]))
            return "Liều 1000 mg."

    monkeypatch.setattr(transformations, "LLMGateway", _Gateway)
    async with ui:
        asked["source_id"] = (await _upload(ui, *_file(), [])).json()["id"]
        answer = await ui.post("/transformations/execute", json=asked)
    assert (answer.status_code, answer.json()["output"]) == (200, "Liều 1000 mg.")
    async with db() as s:
        assert not (await s.scalars(select(AdapterSourceInsight).where(
            AdapterSourceInsight.insight_type == transformation.name))).all()
