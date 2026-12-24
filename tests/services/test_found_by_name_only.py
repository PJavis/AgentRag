"""What the search index holds without a document id is found by a name.

Passages indexed before 2026-11-09 have the title of that time. Until 2026-12-23 a new
name was written to Postgres only. A delete then looked for the new name: the passages of
"scan_0412" stayed and were quoted for ever. A new document that got the old name took them
along instead when it was deleted. The passages in Postgres still say what a document was
first called.

Facts are kept per file name, and two names can come to the same there: deleting "Bỏng.pdf"
took the facts of "Băng.pdf" along."""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import update

from scripts.ops import backfill_document_ids
from src.agentrag.chat.history import ConversationStore
from src.agentrag.config import settings
from src.agentrag.database.models import Document, Project, Segment
from src.agentrag.graph.structmem_service import StructMemService
from src.agentrag.ingestion import pipeline
from src.agentrag.ingestion.stores import elasticsearch_store
from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore
from src.agentrag.services import document_service
from tests.search_index import SearchIndex
from tests.services.test_reingest_in_place import ingest  # noqa: F401

pytestmark = pytest.mark.needs_postgres


class _Store(ElasticsearchStore):
    """The real one, but for the bulk request of an ingest."""

    async def index_segments(self, chunks, title, document_id=None):
        self.client.rows["seg"] += [{"document_title": title, "document_id": document_id, "content": c["content"]}
                                    for c in chunks]


@pytest.fixture
def index(monkeypatch, tmp_path) -> SearchIndex:
    index = SearchIndex(seg=[], mem=[])
    monkeypatch.setattr(elasticsearch_store, "_SHARED_ES_CLIENT", index)
    for name, value in {"ELASTICSEARCH_INDEX_NAME": "seg", "STRUCTMEM_INDEX": "mem",
                        "IMAGE_STORAGE_DIR": str(tmp_path / "images")}.items():
        monkeypatch.setattr(settings, name, value)
    return index


@pytest.fixture
def document(db):
    async def _make(title: str, first: str | None = None, source_id: str | None = None) -> uuid.UUID:
        """`first` is what it was called when it was ingested."""
        async with db() as s:
            project = Project(name="p")
            s.add(project)
            await s.flush()
            doc = Document(project_id=project.id, title=title, source_type="pdf",
                           source_id=source_id or f"{uuid.uuid4()}/x.pdf")
            s.add(doc)
            await s.flush()
            s.add(Segment(document_id=doc.id, content="Liều", extra_metadata={"document_title": first or title}))
            await s.commit()
            return doc.id

    return _make


@pytest.fixture
def names() -> tuple[str, str]:
    """Of a scan: its first name and what somebody called it later."""
    tag = uuid.uuid4().hex
    return f"scan_{tag}", f"Phác đồ suy tim {tag}"


@pytest.mark.parametrize("indexed_as", ["first", "present"])  # a rename changes the index too since 2026-12-23
async def test_they_go_with_their_renamed_document(document, index, names, indexed_as):
    first, present = names
    doc = await document(present, first)
    index.rows["seg"] = [{"document_title": first if indexed_as == "first" else present}, {"document_title": "other"}]
    await document_service.delete_document(doc)
    assert index.rows["seg"] == [{"document_title": "other"}]


async def test_they_stay_when_a_newer_document_of_that_name_goes(document, index, names):
    first, present = names
    renamed, newer = await document(present, first), await document(first)
    index.rows["seg"] = [{"document_title": first}, {"document_title": first, "document_id": str(newer)}]
    await document_service.delete_document(newer)
    assert index.rows["seg"] == [{"document_title": first}]
    await document_service.delete_document(renamed)
    assert index.rows["seg"] == []


async def test_a_new_name_reaches_them_and_not_those_of_a_namesake(db, document, index, names):
    """Search matches on the title in the index."""
    first, present = names
    renamed, newer = await document(present, first), await document(first)

    async def rename(doc, title):
        async with db() as s:
            await document_service.rename_document(s, await s.get(Document, doc), title)
            await s.commit()

    index.rows["seg"] = [{"document_title": first}]
    await rename(newer, "Phác đồ 2026")
    assert index.rows["seg"] == [{"document_title": first}]
    await rename(renamed, "Suy tim 2026")
    assert index.rows["seg"] == ([{"document_title": first}])  # the newer one was ingested under that name
    async with db() as s:
        await s.delete(await s.get(Document, newer))
        await s.commit()
    await rename(renamed, "Suy tim")
    assert index.rows["seg"] == [{"document_title": "Suy tim"}]


async def test_a_new_version_replaces_them(db, ingest, index, monkeypatch, names):  # noqa: F811
    """The save replaces the passages in Postgres, and with them what the document was first called."""
    monkeypatch.setattr(pipeline, "ElasticsearchStore", _Store)
    first, present = names
    doc_id = uuid.UUID((await ingest(ingest.old))["document_id"])
    async with db() as s:
        doc = await s.get(Document, doc_id)
        doc.title = present
        await s.execute(update(Segment).where(Segment.document_id == doc_id).values(
            extra_metadata={"document_title": first}))
        # Once there could be several rows for one file. They are merged into the oldest.
        copy = Document(project_id=doc.project_id, title="Bản sao", source_type="markdown", source_id=doc.source_id)
        s.add(copy)
        await s.flush()
        s.add(Segment(document_id=copy.id, content=ingest.old, extra_metadata={"document_title": f"{first} (2)"}))
        await s.commit()
    index.rows["seg"] = [{"document_title": t, "content": ingest.old} for t in (first, f"{first} (2)", "other")]

    await ingest(ingest.new)

    assert index.rows["seg"] == [
        {"document_title": "other", "content": ingest.old},
        {"document_title": present, "document_id": str(doc_id), "content": ingest.new},
    ]


@pytest.mark.parametrize("apply", [False, True])
async def test_the_script_that_adds_the_ids_knows_the_first_name(document, index, names, apply):
    first, present = names
    taken = f"Bài giảng {uuid.uuid4().hex}"
    doc = await document(present, first)
    two = [await document("Bài giảng tim mạch", taken), await document(taken)]
    index.rows["seg"] = [{"document_title": t} for t in (first, present, taken)]

    report = await backfill_document_ids.backfill(apply)

    assert (report["stamped"], report["documents"], report["unstamped_left"]) == (2, 1, 1 if apply else 3)
    (ambiguous, found), = report["ambiguous_titles"].items()
    assert (ambiguous, set(found["document_ids"]), found["segments"]) == (taken, {str(i) for i in two}, 1)
    assert [row.get("document_id") for row in index.rows["seg"]] == ([str(doc)] * 2 if apply else [None] * 2) + [None]


# ── facts, which are kept per file name ──────────────────────────────────────


@pytest.fixture
def facts(index):
    """Facts of two files of a folder. Their group is made from the file name, and every
    letter with a mark becomes "_" in it: these two have the same one."""
    tag = uuid.uuid4().hex
    burns, bandage = f"Bỏng {tag}.pdf", f"Băng {tag}.pdf"
    group = StructMemService.normalize_group_id(burns)
    assert group == StructMemService.normalize_group_id(bandage)
    index.rows["mem"] = [{"group_id": group, "document_title": name.removesuffix(".pdf")} for name in (burns, bandage)]
    return burns, bandage


async def test_facts_stay_with_a_file_whose_name_differs_in_a_mark_only(document, index, facts):
    burns, bandage = [await document(name.removesuffix(".pdf"), source_id=name) for name in facts]
    await document_service.delete_document(burns)
    assert [f["document_title"] for f in index.rows["mem"]] == [facts[1].removesuffix(".pdf")]
    await document_service.delete_document(bandage)
    assert index.rows["mem"] == []


async def test_a_new_version_of_the_other_file_leaves_them_too(document, ingest, index, monkeypatch):  # noqa: F811
    monkeypatch.setattr(pipeline, "ElasticsearchStore", _Store)
    name = ingest.source_id.removesuffix(".md")
    await ingest(ingest.old)
    await document("Bản khác", source_id=f"{name} md")
    group = StructMemService.normalize_group_id(ingest.source_id)
    index.rows["mem"] = [{"group_id": group, "document_title": title} for title in (name, "Bản khác")]
    await ingest(ingest.new)
    assert [f["document_title"] for f in index.rows["mem"]] == ["Bản khác"]


async def test_a_delete_finds_the_ids_in_an_index_that_has_them_as_text(document, index, monkeypatch):
    """scripts/migrate_structmem_indices.py makes such indexes. The delete was reported as done,
    and what the document or the chat had said was still found."""
    index.as_text = {"mem", "chat"}
    name = f"{uuid.uuid4()}/Phác đồ.pdf"
    doc = await document("Phác đồ", source_id=name)
    index.rows["mem"] = [{"group_id": StructMemService.normalize_group_id(name)}, {"group_id": "other"}]
    index.rows["chat"] = [{"conversation_id": "a"}, {"conversation_id": "b"}]
    monkeypatch.setattr(settings, "CHAT_MEMORY_INDEX", "chat")

    await document_service.delete_document(doc)
    await ConversationStore().purge_artifacts(["a"])

    assert index.rows["mem"] == [{"group_id": "other"}] and index.rows["chat"] == [{"conversation_id": "b"}]
