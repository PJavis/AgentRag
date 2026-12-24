"""A document that is gone from the list must be gone from the answers too.

While Elasticsearch was down, a delete removed the row and answered "deleted".
The passages stayed in the index, were quoted again once it was back, and no
second delete could reach them: the document no longer existed. The same happened
when it answered but could not delete, just restarted or with a full disk."""
from __future__ import annotations

import asyncio
import copy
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
from src.agentrag.chat.history import ConversationStore
from src.agentrag.common.pictures import picture_folder
from src.agentrag.config import settings
from src.agentrag.database import engine
from src.agentrag.database.locks import STAYS
from src.agentrag.database.models import Conversation, Document, Project, Segment, User
from src.agentrag.graph.structmem_service import StructMemService
from src.agentrag.ingestion import dedupe_corpus
from src.agentrag.ingestion.stores import elasticsearch_store
from src.agentrag.ingestion.upload_jobs import link_to_notebooks, lock_notebooks
from src.agentrag.services import document_service
from tests.locks import somebody_waits_for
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
    assert (answer.status_code, answer.json()["detail"]) == (503, document_service.SEARCH_INDEX_DOWN)
    assert await _left(db, ids) == {"user", "document", "notebook"}


async def _shown(ui, source: uuid.UUID) -> tuple[str, str]:
    answer = (await ui.get(f"/on/api/sources/{source}/status")).json()
    return answer["status"], answer["message"]


@pytest.mark.parametrize("path", [
    "/on/api/sources/{document}",
    "/documents/{document}",
    "/on/api/notebooks/{notebook}?delete_exclusive_sources=true",
])
@pytest.mark.parametrize("refuses", [{"mem"}, {"seg", "mem"}])
async def test_a_source_that_the_index_may_have_begun_to_forget_says_so(ui, db, ids, index, path, refuses):
    """Its passages were gone and only the facts were refused, or Elasticsearch went on with the
    delete a minute later. The list said "completed", and no question found the source."""
    index.refuses = refuses
    assert (await ui.delete(path.format(**ids))).status_code == 503
    status, why = await _shown(ui, ids["document"])
    assert status == "failed" and "Delete it again, or retry to keep it" in why  # a retry reads it again


async def test_a_source_that_the_index_never_heard_about_is_as_it_was(ui, ids, search_is_down):
    assert (await ui.delete(f"/on/api/sources/{ids['document']}")).status_code == 503
    assert await _shown(ui, ids["document"]) == ("completed", "")


async def test_only_the_sources_that_were_begun_say_so(ui, db, ids, index):
    second = uuid.uuid4()
    async with db() as s:
        first = await s.get(Document, ids["document"])
        s.add(Document(id=second, project_id=first.project_id, source_type="pdf", source_id="y.pdf", title="y",
                       graph_status="done"))
        await s.flush()
        await s.execute(adapter_notebook_sources.insert().values(notebook_id=ids["notebook"], document_id=second))
        await s.commit()
    index.refuses = {"mem"}
    path = f"/on/api/notebooks/{ids['notebook']}?delete_exclusive_sources=true"
    assert (await ui.delete(path)).status_code == 503
    assert [(await _shown(ui, i))[0] for i in sorted((ids["document"], second))] == ["failed", "completed"]


async def test_a_source_that_is_being_read_is_left_to_its_ingest(ui, db, ids, index):
    """That writes its passages at the end, and the status."""
    async with db() as s:
        (await s.get(Document, ids["document"])).graph_status = "parsing"
        await s.commit()
    index.refuses = {"mem"}
    assert (await ui.delete(f"/on/api/sources/{ids['document']}")).status_code == 503
    assert await _shown(ui, ids["document"]) == ("processing", "")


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


@pytest.fixture
async def many(db, ids) -> list[str]:
    async with db() as s:
        project_id = (await s.get(Document, ids["document"])).project_id
        docs = [Document(id=uuid.uuid4(), project_id=project_id, source_type="pdf", title=f"{uuid.uuid4()}")
                for _ in range(document_service.DELETES_AT_ONCE * 3)]
        s.add_all(docs)
        await s.commit()
    return [f"/on/api/sources/{d.id}" for d in docs]


async def test_a_few_deletes_at_once_and_the_others_wait(ui, index, many):
    """Each holds a connection to the database until the index has answered. With more than 15
    of them nobody else got one, and every page of the app waited as well."""
    held = []
    index.meanwhile = lambda: held.append(engine.pool.checkedout())
    answers = await asyncio.gather(*(ui.delete(path) for path in many))
    assert {a.status_code for a in answers} == {200}
    assert max(held) == document_service.DELETES_AT_ONCE


async def test_those_that_wait_are_told_when_the_index_refuses(ui, db, ids, index, many):
    """Each would take 10 s to find out for itself."""
    index.refuses = {"seg", "mem"}
    answers = await asyncio.gather(*(ui.delete(path) for path in many))
    assert {a.status_code for a in answers} == {503}
    assert len(index.asked) == document_service.DELETES_AT_ONCE
    index.refuses = set()
    assert (await ui.delete(many[-1])).status_code == 200


async def test_nobody_waits_for_a_connection_while_an_account_is_cleaned_up(ids, index):
    held = []
    index.meanwhile = lambda: held.append(engine.pool.checkedout())
    index.refuses = {"seg", "mem"}
    await delete_user_data(str(ids["user"]))
    assert set(held) == {0}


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
    name, second = f"Phác đồ {uuid.uuid4()}", uuid.uuid4()
    async with db() as s:
        first = await s.get(Document, ids["document"])
        first.title = name
        s.add(Document(id=second, project_id=first.project_id, source_type="pdf", source_id=first.source_id, title=name))
        await s.commit()
    index.rows["seg"].append({"document_title": name})  # from before passages had a document id

    answers = await asyncio.gather(*(ui.delete(f"/on/api/sources/{i}") for i in (ids["document"], second)))

    assert [a.status_code for a in answers] == [200, 200]
    assert index.rows["seg"] == [{"document_id": "other"}] and index.rows["mem"] == [{"group_id": "other"}]


async def test_a_notebook_can_be_deleted_while_one_of_its_sources_is(ui, db, ids, index):
    """Neither may hold what the other one waits for: Postgres then ends one of them, a bare 500."""
    async with db() as deleting:
        await deleting.get(Document, ids["document"], with_for_update=True)
        notebook = asyncio.create_task(ui.delete(f"/on/api/notebooks/{ids['notebook']}?delete_exclusive_sources=true"))
        await somebody_waits_for(deleting)
        await document_service.delete_documents_in_session(deleting, [ids["document"]])
        await deleting.commit()
    assert (await notebook).status_code == 200
    assert await _left(db, ids) == {"user"}


async def test_a_notebook_can_be_deleted_while_a_file_is_sent_into_it(ui, db, ids, index):
    """A file that is one of its sources. Both ask for the notebook before the source."""
    async with db() as upload:
        await lock_notebooks(upload, [ids["notebook"]])
        deleting = asyncio.create_task(ui.delete(f"/on/api/notebooks/{ids['notebook']}?delete_exclusive_sources=true"))
        await somebody_waits_for(upload)
        await upload.get(Document, ids["document"], with_for_update=STAYS)
        await link_to_notebooks(upload, ids["document"], [str(ids["notebook"])])
        await upload.commit()
    assert (await deleting).status_code == 200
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
        assert [await s.get(Document, i) is not None for i in copies] == [True, True]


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


@pytest.fixture
async def left_over(db, ids, index, monkeypatch):
    """What the index holds of a document, a file and a chat that are gone, next to those that are not."""
    chat = uuid.uuid4()
    async with db() as s:
        s.add(Conversation(id=chat))
        await s.commit()
    index.rows["seg"] = [{"document_id": str(ids["document"])}, {"document_id": "gone", "document_title": "Liều cũ"}]
    index.rows["mem"][1]["group_id"] = "gone_pdf"
    index.rows["chat"] = [{"conversation_id": str(chat)}, {"conversation_id": "gone"}, {"conversation_id": "gone"}]
    monkeypatch.setattr(settings, "CHAT_MEMORY_INDEX", "chat")
    return index


async def test_facts_of_a_deleted_document_are_found_in_the_group_of_another(left_over):
    """Two files whose names differ in a mark only have one group."""
    group = left_over.rows["mem"][0]["group_id"]
    left_over.rows["mem"] = [{"group_id": group, "document_id": left_over.rows["seg"][0]["document_id"]},
                             {"group_id": group, "document_id": "gone"}, {"group_id": group}]
    report = await purge_orphan_segments.purge(apply=True)
    assert list(report["mem"]["orphans"]) == ["gone"] and "error" not in report
    assert [row.get("document_id") for row in left_over.rows["mem"]] == [left_over.rows["seg"][0]["document_id"], None]


async def test_the_script_only_lists_what_belongs_to_nobody(left_over):
    before = copy.deepcopy(left_over.rows)
    report = await purge_orphan_segments.purge(apply=False)
    assert {name: list(report[name]["orphans"]) for name in ("seg", "mem", "chat")} == {
        "seg": ["gone"], "mem": ["gone_pdf"], "chat": ["gone"]}
    assert left_over.rows == before


async def test_the_script_removes_what_belongs_to_nobody(left_over):
    report = await purge_orphan_segments.purge(apply=True)
    assert "error" not in report and [report[name]["deleted"] for name in ("seg", "mem", "chat")] == [1, 1, 2]
    assert [len(left_over.rows[name]) for name in ("seg", "mem", "chat")] == [1, 1, 1]
    again = await purge_orphan_segments.purge(apply=True)
    assert not any(again[name]["orphans"] for name in ("seg", "mem", "chat"))


@pytest.mark.parametrize("wrong", ["seg", "mem", "chat"])
async def test_an_index_that_looks_wrong_does_not_keep_the_script_from_the_others(left_over, wrong):
    """Most of it belonging to nobody is what a wrong database looks like. Facts of documents
    that were deleted long ago look like that too, and nothing was cleaned at all."""
    key = next(iter(left_over.rows[wrong][0]))
    left_over.rows[wrong] += [{key: f"gone {i}"} for i in range(3)]
    before = copy.deepcopy(left_over.rows)

    report = await purge_orphan_segments.purge(apply=True)

    assert "4 of 5" in report[wrong]["refused"] and wrong in report["error"]  # the error is the exit code 1
    others = {"seg", "mem", "chat"} - {wrong}
    assert left_over.rows[wrong] == before[wrong] and all(len(left_over.rows[name]) == 1 for name in others)
    assert not any("refused" in report[name] for name in others)
    await purge_orphan_segments.purge(apply=True, force=True)
    assert len(left_over.rows[wrong]) == 1


async def test_the_script_reads_an_index_whose_ids_are_text(left_over):
    """scripts/migrate_structmem_indices.py makes such indexes."""
    left_over.as_text = {"mem", "chat"}
    await purge_orphan_segments.purge(apply=True)
    assert [len(left_over.rows[name]) for name in ("seg", "mem", "chat")] == [1, 1, 1]


async def test_passages_without_an_id_are_removed_when_no_document_ever_had_their_title(db, ids, left_over):
    present, first, gone = (f"{name} {uuid.uuid4()}" for name in ("Phác đồ suy tim", "scan_0412", "Warfarin"))
    async with db() as s:
        (await s.get(Document, ids["document"])).title = present
        s.add(Segment(document_id=ids["document"], content="Liều", extra_metadata={"document_title": first}))
        await s.commit()
    left_over.rows["seg"] += [{"document_title": t} for t in (present, first, gone, gone)]

    report = await purge_orphan_segments.purge(apply=True)

    assert report["seg"]["orphans"]["gone"] == {"entries": 1, "title": "Liều cũ"}
    assert report["seg"]["orphans_without_id"] == {gone: 2}
    assert [row.get("document_title") for row in left_over.rows["seg"]] == [None, present, first]


async def test_what_is_remembered_of_a_chat_and_stays_is_logged_with_the_script(db, search_is_down, caplog):
    chat = uuid.uuid4()
    await ConversationStore().purge_artifacts([str(chat)])
    assert str(chat) in caplog.text and "purge_orphan_segments.py" in caplog.text
