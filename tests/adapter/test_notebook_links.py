"""A notebook can be deleted in one tab while another tab adds a file or a note to it."""
from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

import httpx
import pytest
from sqlalchemy import delete, select

from src.agentrag.adapter.db import AdapterNotebook, AdapterSourceInsight, adapter_notebook_sources
from src.agentrag.adapter.routers import sources
from src.agentrag.config import settings
from src.agentrag.database.models import Document, EventLog
from src.agentrag.ingestion import pipeline, upload_jobs
from src.agentrag.services.document_service import delete_documents_in_session
from src.agentrag.worker import pool
from tests.adapter.test_failed_uploads import ui  # noqa: F401
from tests.locks import somebody_waits_for
from tests.services.test_reingest_in_place import _Embedder, ingest  # noqa: F401

pytestmark = pytest.mark.needs_postgres

GONE = str(uuid.uuid4())


@pytest.fixture
async def notebook(db) -> str:
    async with db() as s:
        row = AdapterNotebook(name="Nội tiết")
        s.add(row)
        await s.commit()
        return str(row.id)


async def _upload(ui, name: str, text: str, notebooks: list[str]) -> httpx.Response:  # noqa: F811
    return await ui.post("/sources", files={"file": (f"{name}.md", text.encode())},
                         data={"type": "upload", "notebooks": notebooks})


def _file() -> tuple[str, str]:
    name = uuid.uuid4().hex
    return name, f"Liều tối đa của metformin khi eGFR 30 đến 45 là 1000 mg mỗi ngày, chia hai lần. {name}"


async def _titled(db, name: str) -> list[Document]:
    async with db() as s:
        return list((await s.execute(select(Document).where(Document.title == name))).scalars())


async def _notebooks_of(db, source: str) -> list[str]:
    links = adapter_notebook_sources.c
    async with db() as s:
        found = await s.execute(select(links.notebook_id).where(links.document_id == uuid.UUID(source)))
        return [str(n) for n in found.scalars()]


@pytest.mark.parametrize("other", [GONE, "not-an-id"])
async def test_an_upload_into_a_notebook_that_is_gone_stores_nothing(ui, db, notebook, other):  # noqa: F811
    """It ended in a bare 500 and left a source that was "processing" for ever."""
    name, text = _file()
    async with ui:
        sent = await _upload(ui, name, text, [notebook, other])
    assert (sent.status_code, sent.json()) == (404, {"detail": "Notebook not found"})
    assert await _titled(db, name) == []
    assert not Path(settings.UPLOAD_STAGING_DIR).exists() and not Path(settings.ORIGINALS_DIR).exists()


async def test_the_same_for_a_file_that_is_here_already(ui, db, notebook):  # noqa: F811
    name, text = _file()
    async with ui:
        source = (await _upload(ui, name, text, [])).json()["id"]
        sent = await _upload(ui, name, text, [notebook, GONE])
        assert (sent.status_code, await _notebooks_of(db, source)) == (404, [])
        again = await _upload(ui, name, text, [notebook])
    assert (again.json()["id"], again.json()["deduplicated"]) == (source, True)
    assert await _notebooks_of(db, source) == [notebook]


async def test_no_source_without_its_links(ui, db, notebook, monkeypatch):  # noqa: F811
    async def fails(*_a):
        raise ConnectionError("the database went away")

    monkeypatch.setattr(sources, "link_to_notebooks", fails)
    name, text = _file()
    async with ui:
        with pytest.raises(ConnectionError):
            await _upload(ui, name, text, [notebook])
    assert await _titled(db, name) == []


@pytest.fixture
def looked(monkeypatch) -> asyncio.Event:
    """Set when an upload has seen that its notebooks are there."""
    looked, look = asyncio.Event(), sources._existing_notebooks

    async def _existing_notebooks(*args):
        try:
            return await look(*args)
        finally:
            looked.set()

    monkeypatch.setattr(sources, "_existing_notebooks", _existing_notebooks)
    return looked


@pytest.mark.parametrize("deleted", [True, False])
async def test_an_upload_waits_for_an_open_delete_of_its_notebook(ui, db, notebook, looked, deleted):  # noqa: F811
    """It still saw the notebook. Then the delete was finished, and the link ended in a bare 500."""
    async with ui, db() as s:
        await s.execute(delete(AdapterNotebook).where(AdapterNotebook.id == uuid.UUID(notebook)))
        upload = asyncio.create_task(_upload(ui, *_file(), [notebook]))
        await asyncio.wait_for(looked.wait(), 10)
        await somebody_waits_for(s)
        await (s.commit() if deleted else s.rollback())
        sent = await upload
    assert sent.status_code == 200
    linked = [] if deleted else [notebook]
    assert (sent.json()["notebooks"], await _notebooks_of(db, sent.json()["id"])) == (linked, linked)


async def test_a_file_that_is_here_can_be_sent_while_its_notebook_goes_with_it(ui, db, notebook):  # noqa: F811
    """A delete locks the notebook and then its sources. The upload had the source and then
    asked for the notebook: each waited for the other, until Postgres ended one of them."""
    async with db() as s:
        others = [AdapterNotebook(name=f"Tim mạch {i}") for i in range(4)]
        s.add_all(others)
        await s.commit()
    others = {str(n.id) for n in others}
    file = _file()
    async with ui, db() as s:
        source = (await _upload(ui, *file, [notebook])).json()["id"]
        await s.get(AdapterNotebook, uuid.UUID(notebook), with_for_update=True)
        upload = asyncio.create_task(_upload(ui, *file, [notebook, *others]))
        await somebody_waits_for(s)
        await delete_documents_in_session(s, [uuid.UUID(source)])
        await s.execute(delete(AdapterNotebook).where(AdapterNotebook.id == uuid.UUID(notebook)))
        await s.commit()
        sent = (await upload).json()
    assert sent["id"] != source and set(sent["notebooks"]) == others
    assert set(await _notebooks_of(db, sent["id"])) == others


@pytest.mark.parametrize("deleted", ["notebook", "source"])
async def test_adding_a_source_waits_for_an_open_delete_too(ui, db, notebook, deleted):  # noqa: F811
    name, text = _file()
    async with ui, db() as s:
        source = (await _upload(ui, name, text, [])).json()["id"]
        if deleted == "notebook":
            await s.execute(delete(AdapterNotebook).where(AdapterNotebook.id == uuid.UUID(notebook)))
        else:
            await delete_documents_in_session(s, [uuid.UUID(source)])
        adding = asyncio.create_task(ui.post(f"/notebooks/{notebook}/sources/{source}"))
        await somebody_waits_for(s)
        await s.commit()
        assert (await adding).status_code == 404


async def test_a_notebook_deleted_during_the_ingest_does_not_fail_it(ui, db, notebook, monkeypatch):  # noqa: F811
    async with db() as s:
        doomed = AdapterNotebook(name="Tim mạch")
        s.add(doomed)
        await s.commit()

    class _Slow(_Embedder):
        async def embed(self, texts):
            async with db() as s:
                await s.execute(delete(AdapterNotebook).where(AdapterNotebook.id == doomed.id))
                await s.commit()
            return await super().embed(texts)

    monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Slow())
    name, text = _file()
    async with ui:
        source = (await _upload(ui, name, text, [str(doomed.id), notebook])).json()["id"]
        assert (await ui.get(f"/sources/{source}/status")).json()["status"] == "completed"
    async with db() as s:
        events = await s.execute(select(EventLog.event_type).where(EventLog.target_id == uuid.UUID(source)))
        assert set(events.scalars()) == {"source_uploaded", "ingest_done"}
    assert await _notebooks_of(db, source) == [notebook]


async def test_a_link_needs_a_notebook_and_a_source_that_exist(ui, db, notebook):  # noqa: F811
    name, text = _file()
    async with ui:
        source = (await _upload(ui, name, text, [])).json()["id"]
        answers = {path: (await ui.post(f"/notebooks/{path}")).status_code for path in (
            f"{GONE}/sources/{source}", f"{notebook}/sources/{GONE}")}
        assert answers == dict.fromkeys(answers, 404)
        # A source may be named with its prefix, as in the routes under /sources.
        for path in (f"{notebook}/sources/{source}", f"{notebook}/sources/source:{source}"):
            assert (await ui.post(f"/notebooks/{path}")).status_code == 200
            assert await _notebooks_of(db, source) == [notebook]
            assert (await ui.delete(f"/notebooks/{path}")).status_code == 200
            assert await _notebooks_of(db, source) == []


@pytest.mark.parametrize("path", ["/notes", "/insights/{}/save-as-note"])
async def test_a_note_needs_a_notebook_that_exists_too(ui, db, notebook, path):  # noqa: F811
    """It ended in a bare 500."""
    name, text = _file()
    async with ui, db() as s:
        source = (await _upload(ui, name, text, [])).json()["id"]
        insight = AdapterSourceInsight(source_id=uuid.UUID(source), insight_type="summary", content="Tóm tắt")
        s.add(insight)
        await s.commit()

        async def save(where) -> tuple[int, str | None]:
            sent = await ui.post(path.format(insight.id), json={"content": "Tóm tắt", "notebook_id": where})
            return sent.status_code, sent.json().get("detail")

        assert [await save(where) for where in (notebook, None)] == [(200, None)] * 2
        assert await save(GONE) == (404, "Notebook not found")
        await s.execute(delete(AdapterNotebook).where(AdapterNotebook.id == uuid.UUID(notebook)))
        saving = asyncio.create_task(save(notebook))
        await asyncio.sleep(0.3)
        assert not saving.done()
        await s.commit()
        assert await saving == (404, "Notebook not found")


@pytest.mark.parametrize("where", ["worker", "api"])
async def test_what_is_removed_from_a_notebook_while_it_is_read_stays_removed(ui, db, notebook, monkeypatch, where):  # noqa: F811
    """The end of the ingest linked the notebooks of the upload once more. For a long scan that
    is an hour later, and the chat of this notebook answered from the wrong file."""
    async with db() as s:
        other = AdapterNotebook(name="Tim mạch")
        s.add(other)
        await s.commit()
    name, text = _file()

    class _Slow(_Embedder):
        async def embed(self, texts):
            [doc] = await _titled(db, name)
            async with db() as s:
                await s.execute(delete(adapter_notebook_sources).where(
                    adapter_notebook_sources.c.document_id == doc.id,
                    adapter_notebook_sources.c.notebook_id == uuid.UUID(notebook)))
                await s.commit()
            return await super().embed(texts)

    monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Slow())
    if where == "worker":
        class _Worker:
            async def exists(self, _key):
                return 1

            async def delete(self, _key):
                pass

            async def enqueue_job(self, _name, _job_id, **job):
                return await upload_jobs.run_upload_ingest(**job, queued=True)

        monkeypatch.setattr(settings, "UPLOAD_INGEST_VIA_WORKER", True)
        monkeypatch.setattr(pool, "_pool", _Worker())
    async with ui:
        source = (await _upload(ui, name, text, [notebook, str(other.id)])).json()["id"]
        assert (await ui.get(f"/sources/{source}/status")).json()["status"] == "completed"
    assert await _notebooks_of(db, source) == [str(other.id)]
