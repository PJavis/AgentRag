"""A document that is gone from the list must be gone from the answers too.

While Elasticsearch was down, a delete removed the row and answered "deleted".
The passages stayed in the index, were quoted again once it was back, and no
second delete could reach them: the document no longer existed. The same happened
when it answered but could not delete, just restarted or with a full disk."""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from elasticsearch import AsyncElasticsearch

import main
from scripts.ops import purge_orphan_segments
from src.agentrag.adapter.account_deletion import delete_user_data
from src.agentrag.adapter.db import AdapterNotebook, adapter_notebook_sources
from src.agentrag.common.pictures import picture_folder
from src.agentrag.config import settings
from src.agentrag.database.models import Document, Project, Segment, User
from src.agentrag.graph.structmem_service import StructMemService
from src.agentrag.ingestion import dedupe_corpus
from src.agentrag.ingestion.stores import elasticsearch_store
from src.agentrag.services import document_service
from tests.search_index import SearchIndex

pytestmark = pytest.mark.needs_postgres


@pytest.fixture
async def ui(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "AUTH_ENABLED", False)
    monkeypatch.setattr(settings, "IMAGE_STORAGE_DIR", str(tmp_path / "images"))
    monkeypatch.setattr(settings, "ORIGINALS_DIR", str(tmp_path / "originals"))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t") as client:
        yield client


@pytest.fixture
async def search_is_down(monkeypatch):
    client = AsyncElasticsearch(["http://127.0.0.1:9"])  # nothing listens there
    monkeypatch.setattr(elasticsearch_store, "_SHARED_ES_CLIENT", client)
    yield
    await client.close()


@pytest.fixture
def index(monkeypatch, ids) -> SearchIndex:
    """Two passages and a fact of the document, and one of each of another document."""
    mine, group = str(ids["document"]), StructMemService.normalize_group_id(f"{ids['document']}/x.pdf")
    index = SearchIndex(
        seg=[{"document_id": mine}, {"document_id": mine}, {"document_id": "other"}],
        mem=[{"group_id": group}, {"group_id": "other"}],
    )
    monkeypatch.setattr(elasticsearch_store, "_SHARED_ES_CLIENT", index)
    monkeypatch.setattr(settings, "ELASTICSEARCH_INDEX_NAME", "seg")
    monkeypatch.setattr(settings, "STRUCTMEM_INDEX", "mem")
    return index


@pytest.fixture(params=["down", "refuses"])
def search_fails(request) -> None:
    """It does not answer at all, or it answers and cannot delete."""
    if request.param == "down":
        request.getfixturevalue("search_is_down")
    else:
        request.getfixturevalue("index").refuses = {"seg", "mem"}


@pytest.fixture
async def ids(db):
    """A user with one document, which is in one notebook."""
    new = {name: uuid.uuid4() for name in ("user", "document", "notebook")}
    async with db() as s:
        project = Project(name="p")
        s.add_all([project, User(id=new["user"], email=f"{new['user']}@t.test"),
                   AdapterNotebook(id=new["notebook"], name="Nội tiết")])
        await s.flush()
        s.add(Document(id=new["document"], project_id=project.id, user_id=new["user"], source_type="pdf",
                       source_id=f"{new['document']}/x.pdf", title="x", graph_status="done"))
        await s.flush()
        await s.execute(adapter_notebook_sources.insert().values(
            notebook_id=new["notebook"], document_id=new["document"]))
        await s.commit()
    return new


async def _left(db, ids) -> set[str]:
    async with db() as s:
        rows = {"user": User, "document": Document, "notebook": AdapterNotebook}
        return {name for name, model in rows.items() if await s.get(model, ids[name])}


@pytest.mark.parametrize("path", [
    "/on/api/sources/{document}",
    "/documents/{document}",
    "/on/api/notebooks/{notebook}?delete_exclusive_sources=true",
])
async def test_nothing_is_deleted_while_search_cannot_delete_it(ui, db, ids, search_fails, path):
    answer = await ui.delete(path.format(**ids))
    assert answer.status_code == 503
    assert "nothing was deleted" in answer.json()["detail"]
    assert await _left(db, ids) == {"user", "document", "notebook"}


@pytest.mark.parametrize("refuses", ["seg", "mem"])
@pytest.mark.parametrize("path", [
    "/on/api/sources/{document}",
    "/on/api/notebooks/{notebook}?delete_exclusive_sources=true",
])
async def test_a_second_delete_finishes_the_work(ui, db, ids, index, tmp_path, path, refuses):
    pictures = tmp_path / "images" / picture_folder(f"{ids['document']}/x.pdf")
    pictures.mkdir(parents=True)
    index.refuses = {refuses}
    assert (await ui.delete(path.format(**ids))).status_code == 503
    assert pictures.exists()  # the document is still there, and shows them

    index.refuses = set()
    assert (await ui.delete(path.format(**ids))).status_code == 200
    assert "document" not in await _left(db, ids)
    assert index.rows["seg"] == [{"document_id": "other"}] and index.rows["mem"] == [{"group_id": "other"}]
    assert not pictures.exists()


async def test_a_delete_gives_up_at_the_first_index_that_fails(ui, ids, index):
    """There are four, and one that does not answer takes 10 s to say so."""
    index.refuses = {"seg", "mem"}
    await ui.delete("/on/api/sources/{document}".format(**ids))
    assert index.asked == ["seg"]


async def test_a_notebook_whose_documents_stay_needs_no_search(ui, db, ids, search_fails):
    assert (await ui.delete(f"/on/api/notebooks/{ids['notebook']}")).status_code == 200
    assert await _left(db, ids) == {"user", "document"}


async def test_the_store_says_what_it_could_not_remove(search_is_down):
    """It said "skip", the word for an index that does not exist."""
    removed = await elasticsearch_store.ElasticsearchStore().delete_document("x", document_id="d", group_id="g")
    assert set(removed.values()) == {"error:ConnectionError"}
    assert document_service.purge_failed(removed)


@pytest.mark.parametrize(("conflicts", "failed"), [([1, 0], False), ([1] * 9, True)])
async def test_it_looks_again_when_a_passage_was_changed_in_that_moment(monkeypatch, conflicts, failed):
    """Elasticsearch leaves out what a rename, or another delete, touches meanwhile."""
    store = elasticsearch_store.ElasticsearchStore()
    monkeypatch.setattr(store, "client", SimpleNamespace(delete_by_query=AsyncMock(
        side_effect=lambda **_kw: {"deleted": 3, "version_conflicts": conflicts.pop(0) if conflicts else 0})))
    removed = await store.delete_document("x", document_id="d")
    assert document_service.purge_failed(removed) is failed
    assert failed or removed[store.index_name] == 6


async def test_a_delete_waits_for_an_ingest_that_is_saving(db, ids, index):
    """It took the passages first. Those saved a moment later kept the row from
    going: the reader got a 500 and the source stayed."""
    async with db() as ingest:
        ingest.add(Segment(document_id=ids["document"], content="Liều", position=0, segment_type="text"))
        await ingest.flush()
        deleting = asyncio.create_task(document_service.delete_document(ids["document"]))
        await asyncio.sleep(0.3)
        assert not deleting.done()
        await ingest.commit()
    assert await deleting
    assert await _left(db, ids) == {"user", "notebook"}


async def test_two_documents_of_one_name_that_are_deleted_at_once_leave_nothing(ui, db, ids, index):
    """The web app deletes a selection all at once. What is known by the name only belongs to
    both, so it stays with the other document: each of the two left it to the other."""
    name, copy = f"Phác đồ {uuid.uuid4()}", uuid.uuid4()
    async with db() as s:
        first = await s.get(Document, ids["document"])
        first.title = name
        s.add(Document(id=copy, project_id=first.project_id, source_type="pdf", source_id=first.source_id, title=name))
        await s.commit()
    index.rows["seg"].append({"document_title": name})  # from before passages had a document id

    answers = await asyncio.gather(*(ui.delete(f"/on/api/sources/{i}") for i in (ids["document"], copy)))

    assert [a.status_code for a in answers] == [200, 200]
    assert index.rows["seg"] == [{"document_id": "other"}] and index.rows["mem"] == [{"group_id": "other"}]


async def test_a_notebook_can_be_deleted_while_one_of_its_sources_is(ui, db, ids, index):
    """Neither may hold what the other one waits for: Postgres then ends one of them, a bare 500."""
    async with db() as deleting:
        source = await deleting.get(Document, ids["document"], with_for_update=True)
        notebook = asyncio.create_task(ui.delete(f"/on/api/notebooks/{ids['notebook']}?delete_exclusive_sources=true"))
        await asyncio.sleep(0.3)
        await document_service.delete_documents_in_session(deleting, [source])
        await deleting.commit()
    assert (await notebook).status_code == 200
    assert await _left(db, ids) == {"user"}


async def test_an_account_is_deleted_all_the_same_and_the_log_says_what_is_left(ui, db, ids, search_fails, caplog):
    await delete_user_data(str(ids["user"]))
    assert await _left(db, ids) == {"notebook"}
    assert str(ids["document"]) in caplog.text and "purge_orphan_segments.py" in caplog.text


async def test_an_account_takes_along_whatever_the_index_lets_go(ids, index):
    index.refuses = {"seg"}
    await delete_user_data(str(ids["user"]))
    assert index.rows["mem"] == [{"group_id": "other"}]


async def test_removing_duplicates_stops_when_a_copy_cannot_be_deleted(db, ids, search_fails, monkeypatch, tmp_path):
    async def _no_backup(*_a):
        return 0

    monkeypatch.setattr(dedupe_corpus, "_backup", _no_backup)
    copies = []
    async with db() as s:
        original = await s.get(Document, ids["document"])
        for _ in range(2):
            copies.append(uuid.uuid4())
            s.add(Document(id=copies[-1], project_id=original.project_id, source_type="pdf", title="x"))
        await s.commit()
    group = dedupe_corpus.Group("sha", None, {"id": str(ids["document"])}, [{"id": str(i)} for i in copies])

    stats = await dedupe_corpus.apply([group], tmp_path)

    assert stats["deleted"] == 0 and len(stats["errors"]) == 1
    async with db() as s:
        assert [await s.get(Document, copy) is not None for copy in copies] == [True, True]


async def test_the_backup_of_a_copy_keeps_what_a_refused_delete_has_removed(db, ids, tmp_path):
    """The delete can be refused after some passages are gone. The next run saves the copy again."""
    async def _count(**_kw):
        return {"count": len(hits)}

    async def _search(**_kw):
        return {"hits": {"hits": hits}}

    es = SimpleNamespace(index_name="seg", client=SimpleNamespace(count=_count, search=_search))
    async with db() as s:
        for hits in ([{"_id": "1", "_source": {}}, {"_id": "2", "_source": {}}], [{"_id": "2", "_source": {}}], []):
            await dedupe_corpus._backup(es, s, str(ids["document"]), tmp_path)
    saved = (tmp_path / f"{ids['document']}.es.jsonl").read_text().splitlines()
    assert {json.loads(line)["_id"] for line in saved} == {"1", "2"}


# ── what an operator runs afterwards ─────────────────────────────────────────


class _Index:
    """As much of Elasticsearch as the script uses."""

    def __init__(self, **rows: list[dict]):
        self.rows = rows
        self.indices = SimpleNamespace(exists=self._exists)

    async def _exists(self, *, index):
        return index in self.rows

    async def search(self, *, index, aggs, **_kw):
        by = aggs["docs"]["composite"]["sources"][0]["id"]["terms"]["field"]
        keys = sorted({row[by] for row in self.rows[index]})
        return {"aggregations": {"docs": {"buckets": [
            {"key": {"id": key}, "doc_count": sum(row[by] == key for row in self.rows[index]),
             "title": {"hits": {"hits": [{"_source": {"document_title": "x"}}]}}} for key in keys]}}}

    async def delete_by_query(self, *, index, body, **_kw):
        (by, key), = body["query"]["term"].items()
        kept = [row for row in self.rows[index] if row[by] != key]
        deleted, self.rows[index] = len(self.rows[index]) - len(kept), kept
        return {"deleted": deleted}


@pytest.mark.parametrize("apply", [False, True])
async def test_the_script_finds_passages_and_facts_without_a_document(db, ids, monkeypatch, apply):
    mine, gone = str(ids["document"]), str(uuid.uuid4())
    group, lost = StructMemService.normalize_group_id(f"{mine}/x.pdf"), "a_deleted_document_x_pdf"
    index = _Index(seg=[{"document_id": mine}, {"document_id": gone}],
                   mem=[{"group_id": group}, {"group_id": lost}, {"group_id": lost}])
    monkeypatch.setattr(elasticsearch_store, "ElasticsearchStore",
                        lambda: SimpleNamespace(client=index, index_name="seg"))
    monkeypatch.setattr(settings, "STRUCTMEM_INDEX", "mem")

    report = await purge_orphan_segments.purge(apply)

    assert [list(report[name]["orphans"]) for name in ("seg", "mem")] == [[gone], [lost]]
    left = {name: [next(iter(row.values())) for row in rows] for name, rows in index.rows.items()}
    assert left == ({"seg": [mine], "mem": [group]} if apply else
                    {"seg": [mine, gone], "mem": [group, lost, lost]})
