"""A document without a single passage is not "completed".

A scan has no text of its own. It becomes searchable when the background job has
described its pictures, and that can fail: a wrong key, an empty quota. Such a scan
was shown as completed with nothing in it, Retry had nothing to retry, and another
ingest of the folder answered "indexed already".
"""
from __future__ import annotations

import asyncio
import uuid

import fitz
import pytest
from arq import Retry
from sqlalchemy import func, select

from src.agentrag.config import settings
from src.agentrag.database.models import Document, Segment
from src.agentrag.graph import graph_jobs, vision_jobs
from src.agentrag.ingestion import pipeline
from src.agentrag.ingestion.chunkers.hybrid_chunker import HybridChunker
from src.agentrag.services import container
from src.agentrag.worker import functions
from tests.adapter.test_failed_uploads import ui  # noqa: F401
from tests.services.test_reingest_in_place import FakeES, _Embedder, ingest  # noqa: F401

pytestmark = pytest.mark.needs_postgres

WORKS = "Phim X-quang phổi thẳng: tràn dịch màng phổi phải."


class _Queue:
    """The job queue: an id is refused while its job waits or runs, and as long as the
    result of an earlier run is kept."""

    def __init__(self):
        self.waiting: list[tuple[str, str, dict]] = []
        self.results: set[str] = set()

    async def delete(self, key):
        self.results.discard(key.removeprefix("arq:result:"))

    async def zscore(self, _queue, job_id):
        return 1.0 if job_id in [i for _, i, _ in self.waiting] else None

    async def enqueue_job(self, name, _job_id=None, **kwargs):
        job_id = _job_id or uuid.uuid4().hex
        if job_id in self.results or await self.zscore("", job_id):
            return None
        self.waiting.append((name, job_id, kwargs))
        return object()

    def names(self) -> list[str]:
        return [name for name, _, _ in self.waiting]

    async def run(self, name: str) -> None:
        job = next(j for j in self.waiting if j[0] == name)
        try:
            await getattr(functions, name)({"redis": self}, **job[2])
        finally:
            self.waiting.remove(job)
            self.results.add(job[1])


class _Vision:
    """The vision model. `answer`: what it says, or the error it fails with."""

    answer: str | Exception = WORKS
    asked = 0

    async def vision_response(self, *, text_prompt, **_kw):
        if "Transcribe ALL" in text_prompt:  # as OCR, while the file is read: there is no text on an X-ray
            if isinstance(_Vision.answer, Exception):
                raise _Vision.answer
            return "", 1.0
        _Vision.asked += 1
        if isinstance(_Vision.answer, Exception):
            raise _Vision.answer
        return _Vision.answer, 1.0


class _Extractor:
    async def sync_chunks(self, **_kw):
        return []


async def _extractor():
    return _Extractor()


def _scan(pictures: int = 1, grey: int = 90) -> bytes:
    with fitz.open() as pdf:
        for n in range(pictures):
            pixels = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 60))
            pixels.set_rect(pixels.irect, (grey, n, 0))
            pdf.new_page().insert_image(fitz.Rect(0, 0, 60, 60), pixmap=pixels)
        # The rest of the file repeats every 512 seconds: a scan of an earlier run was "indexed already".
        pdf.set_metadata({"title": uuid.uuid4().hex})
        return pdf.tobytes()


@pytest.fixture
def queue(ingest, tmp_path, monkeypatch) -> _Queue:  # noqa: F811
    _Vision.answer, _Vision.asked = WORKS, 0
    jobs = _Queue()

    monkeypatch.setattr(pipeline, "get_pool", lambda: jobs)
    monkeypatch.setattr(pipeline, "HybridChunker", HybridChunker)
    monkeypatch.setattr(graph_jobs, "_get_structmem_service", _extractor)
    monkeypatch.setattr(vision_jobs, "LLMGateway", _Vision)
    monkeypatch.setattr(container, "_container", container.ServiceContainer())
    monkeypatch.setattr(container.get_container(), "_llm", _Vision())
    for module in (graph_jobs, vision_jobs):
        monkeypatch.setattr(module, "ElasticsearchStore", FakeES)
        monkeypatch.setattr(module, "build_embedding_provider", lambda _s: _Embedder())
    for name, value in {"VISION_PROVIDER": "ollama", "VISION_INGEST_MODE": "async", "VISION_DESCRIBE_BATCH": 1,
                        "VISION_MAX_CONCURRENCY": 1, "VISION_FLUSH_BATCH_SIZE": 1, "VISUAL_EMBEDDING_ENABLED": False,
                        "VISION_MODEL": "m", "PDF_OCR_VISION_FALLBACK": True, "IMAGE_STORAGE_DIR": str(tmp_path / "images"),
                        "IMAGE_MIN_SIZE_BYTES": 0, "STRUCTMEM_ENABLED": True}.items():
        monkeypatch.setattr(settings, name, value)
    return jobs


@pytest.fixture
def folder(queue, tmp_path):
    """folder(pdf) writes the one scan of the folder and ingests the folder."""
    path = tmp_path / "scans"
    path.mkdir()
    name = f"xquang-{uuid.uuid4().hex}.pdf"

    async def _ingest(pdf: bytes) -> dict:
        (path / name).write_bytes(pdf)
        return (await pipeline.ingest_folder(str(path), graph_ingest_mode="async"))["documents"][0]

    return _ingest


async def _row(db, document_id) -> tuple[str, int]:
    async with db() as s:
        status = await s.scalar(select(Document.graph_status).where(Document.id == uuid.UUID(str(document_id))))
        passages = await s.scalar(select(func.count()).where(Segment.document_id == uuid.UUID(str(document_id))))
    return status, passages


@pytest.mark.parametrize("first, second", [("vision_extract", "graph_ingest"), ("graph_ingest", "vision_extract")])
@pytest.mark.parametrize("cause", ["the model fails", "vision was switched off"])
async def test_a_scan_nobody_could_describe_is_failed_and_can_be_retried(
    ui, queue, monkeypatch, first, second, cause,  # noqa: F811
):
    if cause == "the model fails":
        _Vision.answer = PermissionError("401 bad key")
    async with ui:
        sent = await ui.post("/sources", files={"file": ("xquang.pdf", _scan(pictures=3))}, data={"type": "upload"})
        source = sent.json()["id"]
        if cause == "vision was switched off":
            monkeypatch.setattr(settings, "VISION_PROVIDER", None)
        await queue.run(first)
        await queue.run(second)
        status = (await ui.get(f"/sources/{source}/status")).json()
        assert (status["status"], status["embedded_chunks"]) == ("failed", 0)
        assert "vision model" in status["message"]

        _Vision.answer = WORKS
        monkeypatch.setattr(settings, "VISION_PROVIDER", "ollama")
        await ui.post(f"/sources/{source}/retry")
        await queue.run(first)
        await queue.run(second)
        status = (await ui.get(f"/sources/{source}/status")).json()
        assert (status["status"], status["embedded_chunks"], status["message"]) == ("completed", 3, "")
    assert FakeES.rows == [(source, WORKS)] * 3


async def test_a_description_that_does_not_reach_the_index_does_not_count(db, folder, queue, monkeypatch):
    class _Down(FakeES):
        async def index_segments(self, *_a, **_kw):
            raise ConnectionError("elasticsearch is down")

    monkeypatch.setattr(vision_jobs, "ElasticsearchStore", _Down)
    report = await folder(_scan())
    with pytest.raises(ConnectionError):
        await queue.run("vision_extract")
    async with db() as s:
        doc = await s.get(Document, uuid.UUID(report["document_id"]))
    assert await _row(db, doc.id) == ("failed", 0)
    assert "elasticsearch is down" in doc.graph_last_error


@pytest.mark.parametrize("status", ["done", "done_partial"])
async def test_a_finished_document_without_passages_is_ingested_again(db, folder, queue, status):
    """That is how such scans were left behind."""
    pdf = _scan()
    first = await folder(pdf)
    queue.waiting.clear()
    async with db() as s:
        (await s.get(Document, uuid.UUID(first["document_id"]))).graph_status = status
        await s.commit()

    second = await folder(pdf)

    assert (second["status"], second["document_id"]) == ("ingested", first["document_id"])
    await queue.run("graph_ingest")
    await queue.run("vision_extract")
    assert await _row(db, first["document_id"]) == ("done", 1)
    assert (await folder(pdf))["status"] == "skipped"


@pytest.mark.parametrize("facts", [True, False])
async def test_a_scan_is_left_alone_while_its_pictures_wait(db, folder, queue, monkeypatch, facts):
    """Without text the facts are done at once, and the pictures may wait for hours."""
    monkeypatch.setattr(settings, "STRUCTMEM_ENABLED", facts)
    pdf = _scan()
    first = await folder(pdf)
    assert (await folder(pdf))["status"] == "skipped"
    if facts:
        await queue.run("graph_ingest")
    assert await _row(db, first["document_id"]) == ("done", 0)

    assert (await folder(pdf))["status"] == "skipped"
    assert queue.names() == ["vision_extract"]


async def test_a_version_has_one_vision_job(db, folder, queue):
    """Two would store every description twice."""
    pdf = _scan()
    first = await folder(pdf)
    for _ in range(2):
        async with db() as s:
            (await s.get(Document, uuid.UUID(first["document_id"]))).graph_status = "failed"
            await s.commit()
        assert (await folder(pdf))["status"] == "ingested"
    assert queue.names().count("vision_extract") == 1

    await queue.run("vision_extract")
    async with db() as s:
        (await s.get(Document, uuid.UUID(first["document_id"]))).graph_status = "failed"
        await s.commit()
    await folder(pdf)  # the result of the finished job is still kept
    await queue.run("vision_extract")
    assert await _row(db, first["document_id"]) == ("searchable", 1)
    assert FakeES.rows == [(first["document_id"], WORKS)]


async def test_a_job_that_is_run_again_goes_on_where_it_stopped(db, folder, queue, monkeypatch):
    """The queue runs a job again when the worker was restarted in the middle of it."""
    report = await folder(_scan(pictures=3))
    job = queue.waiting[-1]

    async def _stopped(**_kw):
        _Vision.asked += 1
        if _Vision.asked == 2:
            raise asyncio.CancelledError
        return WORKS, 1.0

    monkeypatch.setattr(_Vision, "vision_response", staticmethod(_stopped))
    with pytest.raises(asyncio.CancelledError):
        await queue.run("vision_extract")
    assert await _row(db, report["document_id"]) == ("searchable", 1)

    queue.waiting.append(job)
    await queue.run("vision_extract")

    assert await _row(db, report["document_id"]) == ("searchable", 3)
    assert len(FakeES.rows) == 3


def _stops_at(call: int):
    """The vision model. The job is cancelled while it is asked for the `call`th time."""
    async def _vision(**_kw):
        _Vision.asked += 1
        if _Vision.asked == call:
            raise asyncio.CancelledError
        return WORKS, 1.0

    return staticmethod(_vision)


async def test_a_worker_that_stops_does_not_make_a_scan_failed(db, folder, queue, monkeypatch):
    """The queue runs the job again. A Retry read the file at the same time, removed what that
    run had stored already, and the scan was "completed" with 10 of its 24 pages."""
    report = await folder(_scan(pictures=2))
    job = queue.waiting[-1]
    monkeypatch.setattr(_Vision, "vision_response", _stops_at(1))
    with pytest.raises(asyncio.CancelledError):
        await queue.run("vision_extract")
    assert await _row(db, report["document_id"]) == ("searchable", 0)

    queue.waiting.append(job)
    await queue.run("vision_extract")
    assert await _row(db, report["document_id"]) == ("searchable", 2)


async def test_a_scan_that_takes_longer_than_one_job_goes_on_in_the_next(db, folder, queue, monkeypatch):
    """It stayed "completed" with the pages that were done when the time was up."""
    monkeypatch.setattr(settings, "STRUCTMEM_JOB_TIMEOUT_SECONDS", 0)
    report = await folder(_scan(pictures=3))
    job = queue.waiting[-1]
    monkeypatch.setattr(_Vision, "vision_response", _stops_at(3))
    with pytest.raises(Retry):  # the queue runs it again
        await queue.run("vision_extract")
    assert await _row(db, report["document_id"]) == ("searchable", 2)

    queue.waiting.append(job)
    await queue.run("vision_extract")
    assert await _row(db, report["document_id"]) == ("searchable", 3)


async def test_a_scan_of_which_nothing_is_described_in_time_is_failed(db, folder, queue, monkeypatch):
    monkeypatch.setattr(settings, "STRUCTMEM_JOB_TIMEOUT_SECONDS", 0)
    report = await folder(_scan())
    monkeypatch.setattr(_Vision, "vision_response", _stops_at(1))
    with pytest.raises(asyncio.CancelledError):
        await queue.run("vision_extract")
    async with db() as s:
        doc = await s.get(Document, uuid.UUID(report["document_id"]))
    assert doc.graph_status == "failed"
    assert "STRUCTMEM_JOB_TIMEOUT_SECONDS" in doc.graph_last_error


@pytest.mark.parametrize("limit, status", [(3600, "enriching"), (0, "done_partial")],
                         ids=["the worker stops", "the time is up"])
async def test_facts_that_are_not_extracted_in_time(db, folder, queue, tmp_path, monkeypatch, limit, status):
    """The document stayed "enriching" for ever, and a copy of its text on the disk. The queue
    only repeats the job of a worker that stops."""
    async def _stopped(_self, **_kw):
        raise asyncio.CancelledError

    monkeypatch.setattr(settings, "STRUCTMEM_JOB_TIMEOUT_SECONDS", limit)
    report = await folder(_scan())
    await queue.run("vision_extract")
    monkeypatch.setattr(_Extractor, "sync_chunks", _stopped)
    with pytest.raises(asyncio.CancelledError):
        await queue.run("graph_ingest")
    assert await _row(db, report["document_id"]) == (status, 1)
    assert len(list((tmp_path / "cache" / "parsed").iterdir())) == (1 if status == "enriching" else 0)


async def test_a_scan_marked_failed_by_a_stopped_job_is_completed_by_the_next_run(db, folder, queue, monkeypatch):
    report = await folder(_scan())
    job = queue.waiting[-1]
    _Vision.answer = PermissionError("401 bad key")
    await queue.run("vision_extract")
    assert await _row(db, report["document_id"]) == ("failed", 0)

    _Vision.answer = WORKS
    queue.waiting.append(job)
    await queue.run("vision_extract")
    assert await _row(db, report["document_id"]) == ("done", 1)


@pytest.mark.parametrize("vision", ["ollama", None])
async def test_the_job_of_an_older_version_stops(db, folder, queue, monkeypatch, vision):
    first = await folder(_scan(grey=40))
    old = queue.waiting[-1]
    second = await folder(_scan(grey=200))
    assert (second["status"], second["document_id"]) == ("ingested", first["document_id"])

    queue.waiting.remove(old)
    queue.waiting.insert(0, old)
    monkeypatch.setattr(settings, "VISION_PROVIDER", vision)
    await queue.run("vision_extract")
    assert (_Vision.asked, FakeES.rows) == (0, [])
    assert await _row(db, first["document_id"]) == ("searchable", 0)
    monkeypatch.setattr(settings, "VISION_PROVIDER", "ollama")
    await queue.run("vision_extract")
    assert await _row(db, first["document_id"]) == ("searchable", 1)


async def test_the_facts_job_of_an_older_version_stops(ingest, queue, monkeypatch):  # noqa: F811
    """Its facts would stand next to those of the new one: the old dose next to the new dose."""
    asked = []

    class _Facts:
        async def sync_chunks(self, chunks, **_kw):
            asked.append(chunks[0]["content"])
            return []

    async def _facts():
        return _Facts()

    monkeypatch.setattr(graph_jobs, "_get_structmem_service", _facts)
    await ingest(ingest.old)
    await ingest(ingest.new)
    await queue.run("graph_ingest")
    assert asked == []
    await queue.run("graph_ingest")
    assert asked == [ingest.new]


async def test_a_scan_that_is_being_read_again_is_not_failed_by_its_last_job(db, folder, queue):
    report = await folder(_scan())
    async with db() as s:
        (await s.get(Document, uuid.UUID(report["document_id"]))).graph_status = "parsing"
        await s.commit()
    _Vision.answer = PermissionError("401 bad key")
    await queue.run("vision_extract")
    assert await _row(db, report["document_id"]) == ("parsing", 0)
