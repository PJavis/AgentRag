"""A changed file must replace its document, not sit next to the old version.

Re-ingest used to delete the row and create one with a new id. The owner,
notebook links and insights went with the old row, and its Elasticsearch
segments stayed searchable under an id no delete could reach: a corrected
guideline kept serving the superseded dose.
"""
from __future__ import annotations

import asyncio
import hashlib
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import delete, select

from src.agentrag.adapter.db import AdapterNotebook, AdapterSourceInsight, adapter_notebook_sources
from src.agentrag.database.models import Document, Project, Segment, User
from src.agentrag.ingestion import dedupe_corpus, pipeline
from src.agentrag.ingestion.connectors import folder
from src.agentrag.ingestion.stores import elasticsearch_store
from src.agentrag.services.document_service import delete_documents_in_session
from tests.locks import somebody_waits_for

pytestmark = pytest.mark.needs_postgres


class FakeES:
    """Segments as (document id, text). Appends on index, like the real store."""

    rows: list[tuple[str, str]] = []
    titles: set[str] = set()

    def __init__(self):
        async def _count(**_kw):
            return {"count": 0}

        async def _search(**_kw):
            return {"hits": {"hits": []}}

        self.index_name = "segments"
        self.client = SimpleNamespace(count=_count, search=_search)

    async def delete_document(self, _titles, document_id=None, **_kw):
        FakeES.rows = [r for r in FakeES.rows if r[0] != document_id]
        return {}

    async def index_segments(self, chunks, title, document_id=None):
        FakeES.rows += [(document_id, c["content"]) for c in chunks]
        FakeES.titles.add(title)

    async def index_entries(self, entries):
        assert entries == []  # nobody extracts facts here


class _Chunker:
    def __init__(self, **_kw):
        pass

    def chunk(self, content, metadata=None):
        return [{"content": content, "content_hash": hashlib.sha256(content.encode()).hexdigest(),
                 "segment_type": "text", "section_path": "", "position": 0, "metadata": {}}]


class _Embedder:
    async def embed(self, texts):
        return [[0.0] for _ in texts]


class _Pool:
    async def enqueue_job(self, *_a, **_kw):
        return None


@pytest.fixture
def ingest(tmp_path, monkeypatch):
    """ingest(text) writes the one guideline file and runs the real pipeline."""
    FakeES.rows, FakeES.titles = [], set()
    monkeypatch.setattr(elasticsearch_store, "ElasticsearchStore", FakeES)
    monkeypatch.setattr(pipeline, "ElasticsearchStore", FakeES)
    monkeypatch.setattr(pipeline, "HybridChunker", _Chunker)
    monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Embedder())
    monkeypatch.setattr(pipeline, "get_pool", lambda: _Pool())
    for name, value in {"VISION_PROVIDER": None, "TAGGING_ENABLED": False, "RAPTOR_ENABLED": False,
                        "CONTEXTUAL_RETRIEVAL_ENABLED": False,
                        "STRUCTMEM_CACHE_DIR": str(tmp_path / "cache")}.items():
        monkeypatch.setattr(pipeline.settings, name, value)
    folder = tmp_path / "docs"
    folder.mkdir()
    name = f"metformin-{uuid.uuid4().hex}.md"

    async def _run(text: str) -> dict:
        (folder / name).write_text(text, encoding="utf-8")
        report = await pipeline.ingest_folder(str(folder), graph_ingest_mode="async")
        return report["documents"][0]

    _run.source_id = name
    # Unique per test: a file whose bytes are already indexed is skipped.
    _run.old = f"Liều tối đa của metformin khi eGFR 30 đến 45 là 2550 mg mỗi ngày, chia ba lần. [{name}]"
    _run.new = f"Liều tối đa của metformin khi eGFR 30 đến 45 là 1000 mg mỗi ngày, ngừng khi dưới 30. [{name}]"
    return _run


async def _attach(s, document_id: uuid.UUID, insight: str) -> uuid.UUID:
    notebook = AdapterNotebook(name="Phác đồ")
    s.add(notebook)
    await s.flush()
    await s.execute(adapter_notebook_sources.insert().values(
        notebook_id=notebook.id, document_id=document_id))
    s.add(AdapterSourceInsight(source_id=document_id, insight_type="summary", content=insight))
    return notebook.id


async def _links(s, document_id) -> tuple[set, set]:
    notebooks = await s.execute(select(adapter_notebook_sources.c.notebook_id).where(
        adapter_notebook_sources.c.document_id == document_id))
    insights = await s.execute(select(AdapterSourceInsight.content).where(
        AdapterSourceInsight.source_id == document_id))
    return set(notebooks.scalars()), set(insights.scalars())


async def test_a_changed_file_keeps_its_document_and_drops_the_old_text(db, ingest):
    first = await ingest(ingest.old)
    doc_id = uuid.UUID(first["document_id"])
    async with db() as s:
        owner = User(email=f"{uuid.uuid4()}@t.test")
        s.add(owner)
        await s.flush()
        (await s.get(Document, doc_id)).user_id = owner.id
        notebook = await _attach(s, doc_id, "Tóm tắt")
        await s.commit()

    second = await ingest(ingest.new)

    assert second["status"] == "ingested"
    assert second["document_id"] == str(doc_id)
    assert FakeES.rows == [(str(doc_id), ingest.new)]  # the 2550 mg text is gone from search
    async with db() as s:
        assert (await s.get(Document, doc_id)).user_id == owner.id
        assert await _links(s, doc_id) == ({notebook}, {"Tóm tắt"})
        texts = (await s.execute(select(Segment.content).where(Segment.document_id == doc_id))).scalars().all()
        assert texts == [ingest.new]


async def test_a_new_version_does_not_come_next_to_an_old_one_that_cannot_be_removed(db, ingest, monkeypatch):
    """Both would be found, and an answer would quote 2550 mg and 1000 mg."""
    first = await ingest(ingest.old)

    class _Refuses(FakeES):
        async def delete_document(self, *_a, **_kw):
            return {"segments": "error:ConnectionTimeout"}

    monkeypatch.setattr(pipeline, "ElasticsearchStore", _Refuses)
    second = await ingest(ingest.new)
    assert (second["status"], second["skip_reason"]) == ("failed", "The search index does not answer. Try again in a moment.")
    assert FakeES.rows == [(first["document_id"], ingest.old)]

    monkeypatch.setattr(pipeline, "ElasticsearchStore", FakeES)
    third = await ingest(ingest.new)
    assert third["status"] == "ingested"
    assert FakeES.rows == [(first["document_id"], ingest.new)]


async def test_duplicate_rows_are_merged_but_another_users_document_is_not(db, ingest):
    first = await ingest(ingest.old)
    keep = uuid.UUID(first["document_id"])
    async with db() as s:
        project = Project(name="p")
        other_user = User(email=f"{uuid.uuid4()}@t.test")
        s.add_all([project, other_user])
        await s.flush()
        twin, foreign = (
            Document(project_id=project.id, source_type="markdown", source_id=ingest.source_id,
                     title="t", content_hash="older", graph_status="done", user_id=user_id)
            for user_id in (None, other_user.id)
        )
        s.add_all([twin, foreign])
        await s.flush()
        twin_id, foreign_id = twin.id, foreign.id
        notebook = await _attach(s, twin_id, "Ghi trên bản sao")
        await s.commit()
    FakeES.rows += [(str(twin_id), ingest.old), (str(foreign_id), "của người khác")]

    second = await ingest(ingest.new)

    assert second["document_id"] == str(keep)
    assert sorted(FakeES.rows) == sorted([(str(keep), ingest.new), (str(foreign_id), "của người khác")])
    async with db() as s:
        assert await s.get(Document, twin_id) is None
        assert await s.get(Document, foreign_id) is not None
        assert await _links(s, keep) == ({notebook}, {"Ghi trên bản sao"})


async def test_a_copy_can_be_merged_while_its_notebook_is_deleted(db, ingest):
    """That delete locks the notebook and then its documents. The ingest had the documents
    and then asked for the notebook, until Postgres ended one of the two."""
    keep = uuid.UUID((await ingest(ingest.old))["document_id"])
    async with db() as s:
        twin = Document(project_id=(await s.get(Document, keep)).project_id, source_type="markdown",
                        source_id=ingest.source_id, title="t", content_hash="older", graph_status="done")
        s.add(twin)
        await s.flush()
        notebook = await _attach(s, twin.id, "Ghi trên bản sao")
        await s.commit()
        await s.get(AdapterNotebook, notebook, with_for_update=True)
        merging = asyncio.create_task(ingest(ingest.new))
        await somebody_waits_for(s)
        await delete_documents_in_session(s, [twin.id])
        await s.execute(delete(AdapterNotebook).where(AdapterNotebook.id == notebook))
        await s.commit()
        report = await merging
        assert (report["status"], report["document_id"]) == ("ingested", str(keep))
        assert await _links(s, keep) == (set(), set())


@pytest.mark.parametrize("theirs", ["another text", "the new version already", "never read"])
async def test_the_document_of_the_folder_is_updated_not_the_one_of_a_user(db, ingest, theirs):
    """Uploads used to be stored under the bare file name too, so a user's document can
    have the source_id of a file in the folder, and can be the older one of the two."""
    text = ingest.new if theirs == "the new version already" else (
        f"Bệnh án của tôi: đang dùng metformin 500 mg mỗi ngày, chức năng thận bình thường. [{ingest.source_id}]")
    own_id = uuid.UUID((await ingest(text))["document_id"])
    async with db() as s:
        own = await s.get(Document, own_id)
        owner = User(email=f"{uuid.uuid4()}@t.test")
        shared = Document(project_id=own.project_id, source_type="markdown", source_id=ingest.source_id,
                          title="Phác đồ metformin", content_hash="older", graph_status="done")
        s.add_all([owner, shared])
        await s.flush()
        own.user_id, own.title = owner.id, "Của tôi"
        if theirs == "never read":
            own.graph_status = "pending"
            await s.execute(delete(Segment).where(Segment.document_id == own_id))
        s.add(Segment(document_id=shared.id, content=ingest.old, content_hash="old", segment_type="text",
                      position=0, version=1))
        await s.commit()
    before = [(str(own_id), text)]
    FakeES.rows, FakeES.titles = [*before, (str(shared.id), ingest.old)], set()

    reports = [await ingest(ingest.new), await ingest(ingest.new)]

    assert [(r["status"], r["document_id"]) for r in reports] == [
        ("ingested", str(shared.id)), ("skipped", str(shared.id))]
    # The name is also sent to the model that writes the context of each passage.
    assert {r["title"] for r in reports} == {"Phác đồ metformin"}
    assert FakeES.rows == [*before, (str(shared.id), ingest.new)]
    assert FakeES.titles == {"Phác đồ metformin"}
    async with db() as s:
        own = await s.get(Document, own_id)
        assert (own.user_id, own.title) == (owner.id, "Của tôi")
        kept = (await s.execute(select(Segment.content).where(Segment.document_id == own_id))).scalars().all()
        assert kept == ([] if theirs == "never read" else [text])


async def test_retry_of_an_old_upload_reads_that_upload(db, ingest, tmp_path):
    """It has the name and the content of a file in the folder. "Unchanged" was said of the
    document of the folder, and the upload stayed "processing"."""
    shared = await ingest(ingest.old)
    async with db() as s:
        doc = await s.get(Document, uuid.UUID(shared["document_id"]))
        owner = User(email=f"{uuid.uuid4()}@t.test")
        s.add(owner)
        await s.flush()
        theirs = Document(project_id=doc.project_id, user_id=owner.id, title="Metformin", source_type=doc.source_type,
                          source_id=doc.source_id, content_hash=doc.content_hash, graph_status="pending")
        s.add(theirs)
        await s.commit()

    run = await pipeline.ingest_folder(str(tmp_path / "docs"), skip_content_duplicates=False, document_id=str(theirs.id))

    assert [(d["status"], d["document_id"]) for d in run["documents"]] == [("ingested", str(theirs.id))]
    assert (str(theirs.id), ingest.old) in FakeES.rows


async def test_the_dedupe_tool_keeps_insights_written_on_the_dropped_copy(db, ingest, tmp_path):
    first = await ingest(ingest.old)
    keep = first["document_id"]
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        copy = Document(project_id=project.id, source_type="markdown", source_id=f"{uuid.uuid4()}.md",
                        title="copy", graph_status="done")
        s.add(copy)
        await s.flush()
        copy_id = copy.id
        notebook = await _attach(s, copy_id, "Chỉ có trên bản sao")
        await s.commit()

    stats = await dedupe_corpus.apply(
        [dedupe_corpus.Group("sha", None, {"id": keep}, [{"id": str(copy_id)}])], tmp_path / "backup")

    assert (stats["deleted"], stats["errors"]) == (1, [])
    async with db() as s:
        assert await s.get(Document, copy_id) is None
        assert await _links(s, uuid.UUID(keep)) == ({notebook}, {"Chỉ có trên bản sao"})
    assert "Chỉ có trên bản sao" in (tmp_path / "backup" / "manifest.jsonl").read_text(encoding="utf-8")


async def test_a_renamed_document_keeps_its_name(ingest, db):
    document_id = uuid.UUID((await ingest(ingest.old))["document_id"])
    async with db() as s:
        (await s.get(Document, document_id)).title = "Phác đồ 2026"
        await s.commit()
    FakeES.titles.clear()

    await ingest(ingest.new)

    async with db() as s:
        assert (await s.get(Document, document_id)).title == "Phác đồ 2026"
    assert FakeES.titles == {"Phác đồ 2026"}


async def test_a_document_renamed_while_it_is_read_is_indexed_under_its_new_name(ingest, db, monkeypatch):
    document_id = uuid.UUID((await ingest(ingest.old))["document_id"])

    class _Renamed(_Embedder):
        async def embed(self, texts):
            async with db() as s:
                (await s.get(Document, document_id)).title = "Phác đồ 2026"
                await s.commit()
            return await super().embed(texts)

    monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Renamed())
    FakeES.titles.clear()
    await ingest(ingest.new)
    assert FakeES.titles == {"Phác đồ 2026"}


async def test_an_unchanged_file_is_skipped_before_the_expensive_steps(ingest, monkeypatch):
    embedded = []

    class _Counting(_Embedder):
        async def embed(self, texts):
            embedded.extend(texts)
            return await super().embed(texts)

    monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Counting())
    first = await ingest(ingest.old)
    second = await ingest(ingest.old)

    assert (second["status"], second["document_id"]) == ("skipped", first["document_id"])
    assert embedded == [ingest.old]
    # It said "skipped" after a changed chunk size too, and nobody knew the index was the old one.
    assert "delete" in second["skip_reason"]


async def test_an_unchanged_file_whose_ingest_failed_is_read_again(db, ingest):
    first = await ingest(ingest.old)
    async with db() as s:
        (await s.get(Document, uuid.UUID(first["document_id"]))).graph_status = "failed"
        await s.commit()

    assert (await ingest(ingest.old))["status"] == "ingested"


async def test_a_file_that_took_the_place_of_another_is_named(ingest, monkeypatch, caplog):
    """Two departments have a phac-do.md each. The second folder replaced the text of the first,
    and the answer was the same "ingested" as for a new file."""
    caplog.set_level("INFO")
    first, other = await ingest(ingest.old), await ingest(ingest.new)
    assert ("replaced" in first, other["status"], other["replaced"]) == (False, "ingested", True)
    named = [r.message for r in caplog.records if ingest.source_id in r.message and "replaced" in r.message]
    assert len(named) == 1

    # The same file, read with other settings.
    monkeypatch.setattr(folder, "_document_cache_key", lambda *_file: "other settings")
    again = await ingest(ingest.new)
    assert (again["status"], "replaced" in again) == ("ingested", False)
