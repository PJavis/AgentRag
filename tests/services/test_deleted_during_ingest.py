"""A document that is deleted while the work on it is running stays deleted.

Reading an upload and the jobs after it take minutes. They asked only at the start
whether the document is still there. A patient record deleted in that time was listed
again, without an owner, or its text stayed in the search index, where no delete
could reach it.
"""
from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

import fitz
import pytest
from sqlalchemy import select

from src.agentrag.adapter.account_deletion import delete_user_data
from src.agentrag.adapter.auth_service import issue_token
from src.agentrag.adapter.upload_dedupe import find_existing_document
from src.agentrag.common.pictures import picture_folder
from src.agentrag.config import settings
from src.agentrag.database.models import Document, EventLog, Project, Segment, User
from src.agentrag.graph import consolidation_jobs, graph_jobs, vision_jobs
from src.agentrag.graph.structmem_service import StructMemService
from src.agentrag.ingestion import pipeline, raptor
from src.agentrag.ingestion.chunkers.hybrid_chunker import HybridChunker
from src.agentrag.ingestion.enrich_jobs import EnrichJob, process_enrich_job
from src.agentrag.ingestion.stores import elasticsearch_store
from src.agentrag.worker import functions
from src.agentrag.services.document_service import (
    SearchIndexDown,
    delete_document,
    delete_documents_in_session,
    purge_if_deleted,
)
from tests.locks import somebody_waits_for
from tests.adapter.test_failed_uploads import ui  # noqa: F401
from tests.services.test_reingest_in_place import FakeES, _Embedder, ingest  # noqa: F401

pytestmark = pytest.mark.needs_postgres

RECORD = "Bệnh nhân Nguyễn Văn A, 62 tuổi, creatinin 5 mg/dL, eGFR 11, chỉ định lọc máu chu kỳ ba lần mỗi tuần."


@pytest.fixture
def jobs(ingest, monkeypatch):  # noqa: F811
    """Names of the jobs that were queued."""
    names: list[str] = []

    class _Pool:
        async def delete(self, *_keys):
            pass

        async def enqueue_job(self, name, **_kw):
            names.append(name)
            return object()

    monkeypatch.setattr(pipeline, "get_pool", lambda: _Pool())
    return names


@pytest.fixture
async def patient(db, monkeypatch):
    """A signed-in user, and what is left of the documents and events of that user."""
    async with db() as s:
        user = User(email=f"{uuid.uuid4()}@t.test")
        s.add(user)
        await s.commit()
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)

    class _Patient:
        id = str(user.id)
        headers = {"Authorization": f"Bearer {issue_token(user)}"}

        async def document(self) -> uuid.UUID | None:
            async with db() as s:
                return await s.scalar(select(Document.id).where(Document.user_id == user.id))

        async def events(self) -> list[str]:
            async with db() as s:
                return list(await s.scalars(select(EventLog.event_type).where(EventLog.user_id == user.id)))

    return _Patient()


async def _upload(ui, patient, name: str, content: bytes) -> str:  # noqa: F811
    """The ingest runs in this process, before the answer comes back."""
    async with ui:
        sent = await ui.post("/sources", files={"file": (name, content)}, data={"type": "upload"},
                             headers=patient.headers)
    assert sent.status_code == 200, sent.text
    return f"{sent.json()['id']}/{name}"


async def _stored(db, source_id: str) -> list:
    async with db() as s:
        return list(await s.scalars(select(Document.id).where(Document.source_id == source_id)))


@pytest.mark.parametrize("deleted", ["source", "account"])
async def test_an_upload_deleted_while_it_is_read_does_not_come_back(ui, db, patient, jobs, monkeypatch, deleted):  # noqa: F811
    class _Meanwhile(_Embedder):
        async def embed(self, texts):
            if deleted == "account":
                await delete_user_data(patient.id)
            else:
                await delete_document(await patient.document())
            return await super().embed(texts)

    monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Meanwhile())
    source_id = await _upload(ui, patient, "benh-an.md", RECORD.encode())

    assert await _stored(db, source_id) == []
    assert (FakeES.rows, jobs) == ([], [])
    # Neither done nor failed: the document is gone because somebody wanted that.
    assert await patient.events() == (["source_uploaded"] if deleted == "source" else [])


async def test_an_upload_deleted_while_it_is_indexed_leaves_nothing_behind(ui, db, patient, jobs, monkeypatch):  # noqa: F811
    class _Late(FakeES):
        async def index_segments(self, chunks, title, document_id=None):
            await delete_document(uuid.UUID(document_id))
            await super().index_segments(chunks, title, document_id)

    monkeypatch.setattr(pipeline, "ElasticsearchStore", _Late)
    source_id = await _upload(ui, patient, "benh-an.md", RECORD.encode())

    assert await _stored(db, source_id) == []
    assert (FakeES.rows, jobs) == ([], [])
    assert await patient.events() == ["source_uploaded"]


@pytest.fixture
async def open_delete(monkeypatch):
    """A delete clears the index before it commits. This one is held between the two for a
    moment. Returns a function that starts it and comes back when the index is cleared."""
    cleared, commit = asyncio.Event(), asyncio.Event()
    running = []

    class _Held(FakeES):
        async def delete_document(self, *args, **kw):
            result = await super().delete_document(*args, **kw)
            cleared.set()
            await commit.wait()
            return result

    monkeypatch.setattr(elasticsearch_store, "ElasticsearchStore", _Held)

    async def start(document_id) -> None:
        running.append(asyncio.create_task(delete_document(uuid.UUID(str(document_id)))))
        await asyncio.wait_for(cleared.wait(), 5)
        asyncio.get_running_loop().call_later(0.3, commit.set)

    yield start
    await asyncio.gather(*running)


async def test_what_is_indexed_while_the_delete_is_open_is_removed(ui, db, patient, jobs, monkeypatch, open_delete):  # noqa: F811
    """Until the delete commits, the ingest sees the row and takes the document for alive."""
    class _Late(FakeES):
        async def index_segments(self, chunks, title, document_id=None):
            await open_delete(document_id)
            await super().index_segments(chunks, title, document_id)

    monkeypatch.setattr(pipeline, "ElasticsearchStore", _Late)
    source_id = await _upload(ui, patient, "benh-an.md", RECORD.encode())

    assert await _stored(db, source_id) == []
    assert (FakeES.rows, jobs) == ([], [])
    assert await patient.events() == ["source_uploaded"]


@pytest.mark.parametrize("ends", ["commit", "rollback"])
async def test_the_question_whether_it_is_deleted_waits_for_an_open_delete(db, indexed, ends):
    async with db() as deleting:
        await delete_documents_in_session(deleting, [indexed])
        asked = asyncio.create_task(purge_if_deleted(indexed, "benh-an"))
        await somebody_waits_for(deleting)
        await getattr(deleting, ends)()
    assert await asked is (ends == "commit")


async def test_a_file_sent_again_while_it_is_deleted_is_read_again(db, indexed):
    """The upload was answered with the source that was just being deleted."""
    async with db() as s:
        (await s.get(Document, indexed)).source_bytes_sha = sha = uuid.uuid4().hex
        await s.commit()
        assert (await find_existing_document(s, sha, None)).id == indexed
    async with db() as deleting, db() as upload:
        await delete_documents_in_session(deleting, [indexed])
        asked = asyncio.create_task(find_existing_document(upload, sha, None))
        await somebody_waits_for(deleting)
        await deleting.commit()
        assert await asked is None


async def test_pictures_taken_from_a_deleted_file_are_removed(ui, db, patient, jobs, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(settings, "VISION_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "IMAGE_STORAGE_DIR", str(tmp_path / "images"))
    monkeypatch.setattr(settings, "IMAGE_MIN_SIZE_BYTES", 0)
    monkeypatch.setattr(pipeline, "HybridChunker", HybridChunker)
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 500, 200), "Bedside ultrasound of the liver: a cyst of 3 cm in segment IV. " * 3)
        pixels = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 60))
        pixels.set_rect(pixels.irect, (90, 90, 90))
        page.insert_image(fitz.Rect(50, 300, 110, 360), pixmap=pixels)
        content = pdf.tobytes()
    begin = pipeline._mark_ingest_progress

    async def _deleted_as_the_reading_begins(source_id, done, total):
        document_id = await patient.document()
        if document_id:
            await delete_document(document_id)
        await begin(source_id, done, total)

    monkeypatch.setattr(pipeline, "_mark_ingest_progress", _deleted_as_the_reading_begins)
    source_id = await _upload(ui, patient, "sieu-am.pdf", content)

    assert await _stored(db, source_id) == []
    assert not (Path(settings.IMAGE_STORAGE_DIR) / picture_folder(source_id)).exists()


@pytest.fixture
async def indexed(db, monkeypatch) -> uuid.UUID:
    """A document whose text is searchable already. The jobs that add to it come next."""
    FakeES.rows, FakeES.titles = [], set()
    monkeypatch.setattr(elasticsearch_store, "ElasticsearchStore", FakeES)
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        doc = Document(project_id=project.id, title=f"Bệnh án {uuid.uuid4()}", source_type="pdf",
                       source_id=f"{uuid.uuid4()}/benh-an.pdf", content_hash="v1", graph_status="searchable")
        s.add(doc)
        await s.flush()
        s.add(Segment(document_id=doc.id, position=0, content=RECORD))
        await s.commit()
    FakeES.rows.append((str(doc.id), RECORD))
    return doc.id


@pytest.mark.parametrize("pictures_per_call", [1, 2])
@pytest.mark.parametrize("deleted, stored_at_once", [
    ("before the job", 1), ("while a picture is described", 1), ("while a picture is described", 10), ("before it is stored", 1),
])
async def test_pictures_of_a_deleted_document_are_not_indexed(
    db, indexed, monkeypatch, tmp_path, deleted, stored_at_once, pictures_per_call,
):
    calls = 0

    class _Vision:
        async def vision_response(self, **_kw):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.15)  # the delete is over after a few of them, on a busy machine too
            if deleted == "while a picture is described":
                await delete_document(indexed)
            return "Phim X-quang phổi thẳng của bệnh nhân Nguyễn Văn A: tràn dịch màng phổi phải, bóng tim to.", 1.0

        async def vision_response_batch(self, *, images, **_kw):
            return [(await self.vision_response())[0]] * len(images)

    class _Late(_Embedder):
        async def embed(self, texts):
            await delete_document(indexed)
            return await super().embed(texts)

    monkeypatch.setattr(vision_jobs, "ElasticsearchStore", FakeES)
    monkeypatch.setattr(vision_jobs, "LLMGateway", _Vision)
    monkeypatch.setattr(vision_jobs, "build_embedding_provider", lambda _s: _Late())
    for name, value in {"VISION_PROVIDER": "ollama", "VISUAL_EMBEDDING_ENABLED": False, "VISION_MAX_CONCURRENCY": 1,
                        "VISION_DESCRIBE_BATCH": pictures_per_call, "VISION_FLUSH_BATCH_SIZE": stored_at_once}.items():
        monkeypatch.setattr(settings, name, value)
    pictures = [tmp_path / f"p{n}_0.jpg" for n in range(20)]
    for picture in pictures:
        picture.write_bytes(b"x")
    if deleted == "before the job":
        await delete_document(indexed)

    await vision_jobs.process_vision_job(vision_jobs.VisionExtractJob(
        document_id=indexed, title="benh-an",
        image_records=[{"path": str(p), "page": 1, "mime": "image/jpeg"} for p in pictures]))

    assert FakeES.rows == []
    # Every call is paid for. None of the other pictures is described any more.
    calls_made = calls
    assert calls_made == 0 if deleted == "before the job" else calls_made < 5
    await asyncio.sleep(0.4)
    assert calls == calls_made


@pytest.mark.parametrize("deleted", ["before they are indexed", "while they are indexed"])
async def test_summaries_of_a_deleted_document_are_removed(indexed, monkeypatch, open_delete, deleted):
    class _Store(FakeES):
        async def fetch_leaf_segments(self, _document_id):
            return [{"_id": "s1", "content": RECORD, "embedding": [0.0]}]

        async def delete_summary_nodes(self, _document_id):
            await open_delete(indexed)
            if deleted == "before they are indexed":
                await asyncio.sleep(0.5)

    class _Raptor:
        def __init__(self, *_a):
            pass

        async def build(self, _leaves, _title):
            return [{"content": "Tóm tắt: bệnh nhân Nguyễn Văn A lọc máu chu kỳ."}]

    monkeypatch.setattr(raptor, "RaptorBuilder", _Raptor)
    report = await process_enrich_job(
        EnrichJob(document_id=str(indexed), title="benh-an", content_hash="v1", contextualize=False),
        es_store=_Store(), embedder=_Embedder(), gateway=object())

    assert FakeES.rows == []
    assert report["status"] == "stale"


FACT = "Bệnh nhân Nguyễn Văn A có eGFR 11 và lọc máu chu kỳ."


class _Memory(FakeES):
    """Also the facts taken from the documents. Without a group they are deleted by
    the titles, like in the real store."""

    facts: list[dict] = []

    async def delete_document(self, titles, document_id=None, *, group_id=None, **_kw):
        if group_id:
            _Memory.facts = [f for f in _Memory.facts if f["group_id"] != group_id]
        else:
            _Memory.facts = [f for f in _Memory.facts if f["document_title"] not in titles]
        return await super().delete_document(titles, document_id)

    async def index_entries(self, docs):
        _Memory.facts += docs

    index_synthesis = index_entries

    async def get_unconsolidated_entries(self, group_id, document_id, max_size):
        return [f for f in _Memory.facts
                if f["group_id"] == group_id and f.get("document_id") in (None, document_id)]

    async def search_entries(self, **_kw):
        return []

    async def get_entries_by_chunk_position(self, **_kw):
        return []

    async def mark_entries_consolidated(self, _ids):
        pass


class _Extractor:
    """Stands in for the two model calls per passage."""

    asked = 0
    meanwhile = None
    facts = [{"content": FACT}]

    normalize_group_id = staticmethod(StructMemService.normalize_group_id)

    async def sync_chunks(self, **_kw):
        _Extractor.asked += 1
        if _Extractor.meanwhile:
            await _Extractor.meanwhile()
        return [{"chunk_position": 0, "factual_entries": _Extractor.facts}]


@pytest.fixture
def memory(monkeypatch):
    _Memory.facts, _Extractor.asked, _Extractor.meanwhile = [], 0, None

    async def _extractor():
        return _Extractor()

    monkeypatch.setattr(elasticsearch_store, "ElasticsearchStore", _Memory)
    monkeypatch.setattr(graph_jobs, "_get_structmem_service", _extractor)
    for module in (graph_jobs, consolidation_jobs):
        monkeypatch.setattr(module, "ElasticsearchStore", _Memory)
        monkeypatch.setattr(module, "build_embedding_provider", lambda _s: _Embedder())
    monkeypatch.setattr(settings, "STRUCTMEM_CONSOLIDATION_THRESHOLD", 1)
    return _Memory


async def _extract_facts(db, document_id, tmp_path, content_hash=None) -> list[str]:
    """Runs the job. Returns the names of the jobs it queued."""
    async with db() as s:
        source_id = await s.scalar(select(Document.source_id).where(Document.id == document_id))
    parsed = tmp_path / "parsed.txt"
    parsed.write_text(RECORD, encoding="utf-8")
    queued = []

    class _Pool:
        async def enqueue_job(self, name, **_kw):
            queued.append(name)

    if _Extractor.meanwhile == "deleted before the job":
        _Extractor.meanwhile = None
        await delete_document(document_id)
    await graph_jobs.process_graph_job(graph_jobs.GraphIngestJob(
        document_id=document_id, folder_path=str(tmp_path), source_id=source_id, title="benh-an",
        parsed_cache_path=str(parsed), content_hash=content_hash), arq_pool=_Pool())
    assert not parsed.exists()  # it holds the whole text
    return queued


async def test_facts_are_not_extracted_from_a_deleted_document(db, indexed, memory, tmp_path):
    _Extractor.meanwhile = "deleted before the job"
    assert await _extract_facts(db, indexed, tmp_path) == []
    assert (_Extractor.asked, memory.facts) == (0, [])


class _Meanwhile(_Embedder):
    """Something happens while the facts are embedded."""

    def __init__(self, what):
        self.what = what

    async def embed(self, texts):
        await self.what()
        return await super().embed(texts)


@pytest.mark.parametrize("deleted", ["while they are extracted", "while they are embedded"])
async def test_facts_of_a_document_deleted_during_the_extraction_are_not_kept(
        db, indexed, memory, tmp_path, monkeypatch, deleted):
    if deleted == "while they are extracted":
        _Extractor.meanwhile = lambda: delete_document(indexed)
    else:
        embedder = _Meanwhile(lambda: delete_document(indexed))
        monkeypatch.setattr(graph_jobs, "build_embedding_provider", lambda _s: embedder)
    assert await _extract_facts(db, indexed, tmp_path) == []
    assert memory.facts == []


@pytest.mark.parametrize("afterwards", ["failed", "pending", "parsing"])
async def test_facts_do_not_hide_that_a_delete_was_refused(db, indexed, memory, monkeypatch, tmp_path, afterwards):
    """Its passages may be gone, and the source was listed as completed again. After a click on
    Retry too: the ingest then found a finished document, and skipped the file."""
    async def _refused(*_args, **_kw):
        return {"seg": 2, "mem": "error:ApiError"}

    async def _delete():
        with pytest.raises(SearchIndexDown):
            await delete_document(indexed)
        if afterwards != "failed":
            async with db() as s:
                (await s.get(Document, indexed)).graph_status = afterwards
                await s.commit()

    monkeypatch.setattr(memory, "delete_document", _refused)
    _Extractor.meanwhile = _delete
    await _extract_facts(db, indexed, tmp_path)
    async with db() as s:
        doc = await s.get(Document, indexed)
    assert doc.graph_status == afterwards and "not completely deleted" in doc.graph_last_error


@pytest.mark.parametrize("changed", ["before the job", "during the extraction", "not at all"])
@pytest.mark.parametrize("facts", [1, 0])
async def test_facts_of_an_older_version_of_the_file_are_not_kept(db, indexed, memory, monkeypatch, tmp_path, changed, facts):
    """The old dose stood next to the new one: the job of the new version removes nothing."""
    async def new_version():
        async with db() as s:
            (await s.get(Document, indexed)).content_hash = "new"
            await s.commit()

    async with db() as s:
        old = await s.scalar(select(Document.content_hash).where(Document.id == indexed))
    if changed == "before the job":
        await new_version()
    elif changed == "during the extraction":
        _Extractor.meanwhile = new_version
    monkeypatch.setattr(_Extractor, "facts", _Extractor.facts[:facts])
    queued = await _extract_facts(db, indexed, tmp_path, content_hash=old)
    kept = changed == "not at all"
    assert (len(memory.facts), queued) == ((facts, ["consolidate"]) if kept else (0, []))
    assert _Extractor.asked == (0 if changed == "before the job" else 1)
    async with db() as s:
        assert ((await s.get(Document, indexed)).graph_status == "done") is kept


@pytest.mark.parametrize("moment", [
    "while they are embedded", "while they are stored", "while they are summed up", "while the summary is stored"])
async def test_a_new_version_that_comes_at_the_last_moment_leaves_no_old_facts(
        db, indexed, memory, monkeypatch, tmp_path, moment):
    """Storing the facts takes some seconds, and summing them up asks a model. What was written
    after the new version had cleaned up stayed: the old dose stood next to the new one."""
    ingests = []

    async def _new_version():
        async with db() as s:  # as the ingest saves it
            (await s.get(Document, indexed, with_for_update=True)).content_hash = "v2"
            await s.commit()
        memory.facts = []

    async def _comes(*_args):
        if not ingests:
            ingests.append(asyncio.create_task(_new_version()))
            await asyncio.wait(ingests, timeout=0.5)

    class _Slow(memory):
        async def index_entries(self, docs):
            await _comes()
            await super().index_entries(docs)

        index_synthesis = index_entries

    async def _synthesis(**kw):
        if moment == "while they are summed up":
            await _comes()
        return [{"content": FACT, "group_id": kw["group_id"], "document_title": "benh-an"}]

    module = graph_jobs if moment in ("while they are embedded", "while they are stored") else consolidation_jobs
    if "stored" in moment:
        monkeypatch.setattr(module, "ElasticsearchStore", _Slow)
    if module is graph_jobs:
        if moment == "while they are embedded":
            monkeypatch.setattr(graph_jobs, "build_embedding_provider", lambda _s: _Meanwhile(_comes))
        await _extract_facts(db, indexed, tmp_path, content_hash="v1")
    else:
        monkeypatch.setattr(consolidation_jobs, "_run_synthesis", _synthesis)
        memory.facts = [{"group_id": "g", "content": FACT, "document_title": "benh-an"}]
        await consolidation_jobs.process_consolidation_job(consolidation_jobs.ConsolidationJob(
            group_id="g", document_id=indexed, trigger_chunk_count=1))
    await ingests[0]
    assert memory.facts == []


async def test_the_facts_of_an_older_version_are_not_summed_up(db, indexed, memory, monkeypatch, tmp_path):
    """The new version is saved before the old facts are removed. A job that began in between
    took them for its own, and what it concluded from them stayed."""
    asked, queued = [], []

    async def _synthesis(**kw):
        asked.append(kw)
        return []

    class _Pool:
        async def enqueue_job(self, name, **kw):
            queued.append((name, kw))

    monkeypatch.setattr(consolidation_jobs, "_run_synthesis", _synthesis)
    (tmp_path / "parsed.txt").write_text(RECORD, encoding="utf-8")
    await graph_jobs.process_graph_job(graph_jobs.GraphIngestJob(
        document_id=indexed, folder_path=str(tmp_path), source_id="benh-an.pdf", title="benh-an",
        parsed_cache_path=str(tmp_path / "parsed.txt"), content_hash="v1"), arq_pool=_Pool())
    [(name, job)] = queued
    async with db() as s:
        (await s.get(Document, indexed)).content_hash = "v2"
        await s.commit()
    assert (name, len(memory.facts)) == ("consolidate", 1)
    await functions.consolidate({}, **job)
    assert asked == []


async def test_facts_stay_while_another_document_has_the_same_source_id(db, indexed, memory, tmp_path):
    """The facts of both are one group; uploads were once known by their bare file name."""
    async with db() as s:
        doc = await s.get(Document, indexed)
        s.add(Document(project_id=doc.project_id, title=f"twin {indexed}", source_type="pdf", source_id=doc.source_id))
        await s.commit()
    of_the_twin = {"group_id": StructMemService.normalize_group_id(doc.source_id), "content": "Của bệnh án kia.",
                   "document_title": f"twin {indexed}"}
    memory.facts = [of_the_twin]
    _Extractor.meanwhile = lambda: delete_document(indexed)
    await _extract_facts(db, indexed, tmp_path)
    assert of_the_twin in memory.facts


async def test_an_ingest_that_extracts_the_facts_itself_removes_them_too(db, ingest, memory, monkeypatch):  # noqa: F811
    async def _delete():
        async with db() as s:
            document_id = await s.scalar(select(Document.id).where(Document.source_id == ingest.source_id))
        await delete_document(document_id)

    _Extractor.meanwhile = _delete
    monkeypatch.setattr(pipeline, "ElasticsearchStore", _Memory)
    monkeypatch.setattr(pipeline, "StructMemService", _Extractor)
    run = pipeline.ingest_folder
    monkeypatch.setattr(pipeline, "ingest_folder", lambda folder, **_kw: run(folder, graph_ingest_mode="sync"))

    report = await ingest(ingest.old)

    assert (report["status"], FakeES.rows, memory.facts) == ("deleted", [], [])
    assert await _stored(db, ingest.source_id) == []


@pytest.mark.parametrize("deleted", ["before the job", "during the job"])
async def test_conclusions_from_the_facts_of_a_deleted_document_are_not_kept(db, indexed, memory, monkeypatch, deleted):
    asked = []
    async with db() as s:
        source_id = await s.scalar(select(Document.source_id).where(Document.id == indexed))
    group = StructMemService.normalize_group_id(source_id)

    async def _synthesis(**kw):
        asked.append(1)
        await delete_document(indexed)
        return [{"content": "Bệnh nhân Nguyễn Văn A cần chỉnh liều theo chức năng thận.", "group_id": kw["group_id"],
                 "document_title": "benh-an"}]

    monkeypatch.setattr(consolidation_jobs, "_run_synthesis", _synthesis)
    if deleted == "before the job":
        await delete_document(indexed)
    # Still there after the delete, e.g. because the search index could not be reached.
    memory.facts = [{"group_id": group, "content": FACT, "document_title": "benh-an"}]

    await consolidation_jobs.process_consolidation_job(consolidation_jobs.ConsolidationJob(
        group_id=group, document_id=indexed, trigger_chunk_count=1))

    if deleted == "before the job":
        assert asked == []
    else:
        assert memory.facts == []


@pytest.mark.parametrize("deleted", ["before the job", "during the extraction", "while they are embedded"])
async def test_the_fact_job_leaves_the_pictures_of_a_new_ingest_alone(db, indexed, memory, monkeypatch, tmp_path, deleted):
    """The document was deleted, and its file ingested again. That saves its row last: the job
    found no document to which the pictures belong, and the new one was "done" without them."""
    monkeypatch.setattr(settings, "IMAGE_STORAGE_DIR", str(tmp_path / "images"))
    async with db() as s:
        source_id = await s.scalar(select(Document.source_id).where(Document.id == indexed))
    pictures = tmp_path / "images" / picture_folder(source_id)
    parsed = tmp_path / "parsed.txt"
    parsed.write_text(RECORD, encoding="utf-8")

    async def _again():
        await delete_document(indexed)
        pictures.mkdir(parents=True)  # taken out of the file by the new ingest

    if deleted == "before the job":
        await _again()
    elif deleted == "during the extraction":
        _Extractor.meanwhile = _again
    else:
        monkeypatch.setattr(graph_jobs, "build_embedding_provider", lambda _s: _Meanwhile(_again))
    await graph_jobs.process_graph_job(graph_jobs.GraphIngestJob(
        document_id=indexed, folder_path=str(tmp_path), source_id=source_id, title="benh-an",
        parsed_cache_path=str(parsed), content_hash="v1"))

    assert pictures.exists()
    assert (memory.facts, parsed.exists()) == ([], False)


async def test_a_delete_waits_for_pictures_that_are_being_stored(db, indexed, monkeypatch, tmp_path):
    """It met passages that were not there when it began: a bare 500, and the source stayed."""
    deletes = []

    class _Vision:
        async def vision_response(self, **_kw):
            return "Phim X-quang phổi thẳng: tràn dịch màng phổi phải.", 1.0

    class _Slow(FakeES):
        async def index_segments(self, chunks, title, document_id=None):
            deletes.append(asyncio.create_task(delete_document(indexed)))
            await asyncio.sleep(0.3)
            await super().index_segments(chunks, title, document_id)

    monkeypatch.setattr(vision_jobs, "ElasticsearchStore", _Slow)
    monkeypatch.setattr(vision_jobs, "LLMGateway", _Vision)
    monkeypatch.setattr(vision_jobs, "build_embedding_provider", lambda _s: _Embedder())
    for name, value in {"VISION_PROVIDER": "ollama", "VISUAL_EMBEDDING_ENABLED": False, "VISION_DESCRIBE_BATCH": 1}.items():
        monkeypatch.setattr(settings, name, value)
    (tmp_path / "p1_0.jpg").write_bytes(b"x")

    await vision_jobs.process_vision_job(vision_jobs.VisionExtractJob(
        document_id=indexed, title="benh-an",
        image_records=[{"path": str(tmp_path / "p1_0.jpg"), "page": 1, "mime": "image/jpeg"}]))

    assert (await deletes[0])["document_id"] == str(indexed)
    async with db() as s:
        assert await s.get(Document, indexed) is None
    assert FakeES.rows == []


async def test_facts_can_be_deleted_right_after_they_were_marked(monkeypatch):
    """Elasticsearch deletes no entry that has changed since the last refresh of its index."""
    refreshed = []

    async def _bulk(**kw):
        refreshed.append(kw["refresh"])

    store = elasticsearch_store.ElasticsearchStore()
    monkeypatch.setattr(store.client, "bulk", _bulk)
    await store.mark_entries_consolidated(["entry"])
    await store.client.close()
    assert refreshed == [True]
