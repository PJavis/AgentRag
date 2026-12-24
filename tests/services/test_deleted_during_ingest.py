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
from src.agentrag.common.pictures import picture_folder
from src.agentrag.config import settings
from src.agentrag.database.models import Document, EventLog, Project, Segment, User
from src.agentrag.graph import vision_jobs
from src.agentrag.ingestion import pipeline, raptor
from src.agentrag.ingestion.chunkers.hybrid_chunker import HybridChunker
from src.agentrag.ingestion.enrich_jobs import EnrichJob, process_enrich_job
from src.agentrag.ingestion.stores import elasticsearch_store
from src.agentrag.services.document_service import delete_document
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
@pytest.mark.parametrize("deleted", ["before the job", "while a picture is described", "while it is indexed"])
async def test_pictures_of_a_deleted_document_are_not_indexed(
    db, indexed, monkeypatch, tmp_path, deleted, pictures_per_call,
):
    calls = 0

    class _Vision:
        async def vision_response(self, **_kw):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.05)
            if deleted == "while a picture is described":
                await delete_document(indexed)
            return "Phim X-quang phổi thẳng của bệnh nhân Nguyễn Văn A: tràn dịch màng phổi phải, bóng tim to.", 1.0

        async def vision_response_batch(self, *, images, **_kw):
            return [(await self.vision_response())[0]] * len(images)

    class _Store(FakeES):
        async def index_segments(self, chunks, title, document_id=None):
            await delete_document(indexed)
            await super().index_segments(chunks, title, document_id)

    monkeypatch.setattr(vision_jobs, "ElasticsearchStore", _Store)
    monkeypatch.setattr(vision_jobs, "LLMGateway", _Vision)
    monkeypatch.setattr(vision_jobs, "build_embedding_provider", lambda _s: _Embedder())
    for name, value in {"VISION_PROVIDER": "ollama", "VISUAL_EMBEDDING_ENABLED": False, "VISION_MAX_CONCURRENCY": 1,
                        "VISION_DESCRIBE_BATCH": pictures_per_call, "VISION_FLUSH_BATCH_SIZE": 1}.items():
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
    await asyncio.sleep(0.2)
    assert calls == calls_made


async def test_summaries_of_a_deleted_document_are_removed(indexed, monkeypatch):
    class _Store(FakeES):
        async def fetch_leaf_segments(self, _document_id):
            return [{"_id": "s1", "content": RECORD, "embedding": [0.0]}]

        async def delete_summary_nodes(self, _document_id):
            await delete_document(indexed)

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
