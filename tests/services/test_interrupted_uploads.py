"""An upload whose ingest was killed does not stay "processing" for ever.

The api was restarted while it read the file, or a big PDF killed the worker twice. Nobody
marked the source as failed, and the web app offers Retry only for a failed one.
"""
from __future__ import annotations

import asyncio
import shutil
import uuid
from contextlib import AsyncExitStack
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import func, update

import main
from src.agentrag.adapter.routers import sources
from src.agentrag.config import settings
from src.agentrag.database.models import Document, Project
from src.agentrag.ingestion import pipeline, upload_jobs
from src.agentrag.ingestion.ingest_lock import ingest_lock
from src.agentrag.ingestion.upload_jobs import fail_interrupted_uploads, run_upload_ingest, upload_job_id
from src.agentrag.services.document_service import delete_document
from src.agentrag.worker import pool
from src.agentrag.worker.settings import WorkerSettings
from tests.adapter.test_failed_uploads import ui  # noqa: F401
from tests.services.test_documents_without_passages import _Queue
from tests.services.test_reingest_in_place import FakeES, _Embedder, ingest  # noqa: F401

pytestmark = pytest.mark.needs_postgres

TEXT = "Liều tối đa của metformin khi eGFR 30 đến 45 là 1000 mg mỗi ngày, chia hai lần sau ăn."


@pytest.fixture
def queue(monkeypatch) -> _Queue:
    """The job queue, with a worker that is alive."""
    class _WithWorker(_Queue):
        marked: set[str] = set()  # as running

        async def exists(self, key):
            return "health-check" in key or key.removeprefix("arq:in-progress:") in self.marked

        async def zrem(self, _queue, job_id):
            self.waiting = [job for job in self.waiting if job[1] != job_id]

        async def delete(self, *keys):
            self.marked = self.marked - {key.removeprefix("arq:in-progress:") for key in keys}
            for key in keys:
                await super().delete(key)

    jobs = _WithWorker()
    monkeypatch.setattr(pool, "_pool", jobs)
    monkeypatch.setattr(pipeline, "get_pool", lambda: jobs)
    return jobs


async def _unchanged_for(db, document_id, minutes: float) -> None:
    async with db() as s:
        await s.execute(update(Document).where(Document.id == uuid.UUID(str(document_id))).values(
            updated_at=func.now() - timedelta(minutes=minutes)))
        await s.commit()


async def _document(db, status: str = "pending", minutes: float = 11) -> Document:
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        doc_id = uuid.uuid4()
        doc = Document(id=doc_id, project_id=project.id, title="Phác đồ", source_type="md",
                       source_id=f"{doc_id}/phac-do.md", content_hash="h", graph_status=status)
        s.add(doc)
        await s.commit()
    await _unchanged_for(db, doc_id, minutes)
    return doc


async def _state(db, document_id) -> tuple[str, str | None]:
    async with db() as s:
        doc = await s.get(Document, uuid.UUID(str(document_id)))
    return doc.graph_status, doc.graph_last_error


@pytest.mark.parametrize("killed", ["while it waited", "while it was read"])
async def test_an_upload_nobody_works_on_is_failed_and_can_be_retried(ui, db, queue, monkeypatch, killed):  # noqa: F811
    monkeypatch.setattr(settings, "UPLOAD_INGEST_VIA_WORKER", True)
    async with ui:
        sent = await ui.post("/sources", files={"file": ("a.md", f"{TEXT} {uuid.uuid4()}".encode())}, data={"type": "upload"})
        source = sent.json()["id"]
        queue.waiting.clear()  # the queue gives a job up after the second time
        if killed == "while it was read":
            await pipeline._mark_ingest_progress(f"{source}/a.md", 3, 40)
        await _unchanged_for(db, source, 11)

        await fail_interrupted_uploads()

        assert list(Path(settings.UPLOAD_STAGING_DIR).iterdir()) == []  # Retry takes the stored original
        status = (await ui.get(f"/sources/{source}/status")).json()
        assert (status["status"], "interrupted" in status["message"]) == ("failed", True)
        await ui.post(f"/sources/{source}/retry")
        await queue.run("upload_ingest")
        assert (await ui.get(f"/sources/{source}/status")).json()["status"] == "completed"


@pytest.mark.parametrize("reads_it", ["nobody", "nobody, and no worker is there", "a worker"])
async def test_retry_does_not_wait_for_a_job_that_nobody_runs(ui, db, queue, monkeypatch, reads_it):  # noqa: F811
    """Redis was away when the job had failed. It stayed marked as running for an hour, and its
    file was gone: Retry said "processing" for that time, and then the source failed again."""
    monkeypatch.setattr(settings, "UPLOAD_INGEST_VIA_WORKER", True)
    async with ui, AsyncExitStack() as stack:
        sent = await ui.post("/sources", files={"file": ("a.md", f"{TEXT} {uuid.uuid4()}".encode())}, data={"type": "upload"})
        source = sent.json()["id"]
        [old] = queue.waiting
        queue.marked = {old[1]}
        async with db() as s:
            (await s.get(Document, uuid.UUID(source))).graph_status = "failed"
            await s.commit()
        if reads_it == "a worker":  # a refused delete marks the source as failed while it is read
            await stack.enter_async_context(ingest_lock(f"{source}/a.md"))
        else:
            for copy in Path(settings.UPLOAD_STAGING_DIR).iterdir():
                shutil.rmtree(copy)
        if reads_it == "nobody, and no worker is there":
            monkeypatch.setattr(sources, "_WORKER_HEALTH_KEY", "none")

        await ui.post(f"/sources/{source}/retry")

        if reads_it == "a worker":
            assert (queue.waiting, queue.marked) == ([old], {old[1]})
            return
        assert queue.marked == set()
        if reads_it == "nobody":
            await queue.run("upload_ingest")
        assert queue.names() == ["graph_ingest"]
        assert (await ui.get(f"/sources/{source}/status")).json()["status"] == "completed"


@pytest.mark.parametrize("why", ["it changed a minute ago", "its job is in the queue", "somebody reads it"])
async def test_an_upload_somebody_works_on_is_left_alone(db, queue, why):
    doc = await _document(db, minutes=1 if why == "it changed a minute ago" else 11)
    async with AsyncExitStack() as stack:
        if why == "its job is in the queue":
            await queue.enqueue_job("upload_ingest", _job_id=upload_job_id(doc.id))
        if why == "somebody reads it":
            await stack.enter_async_context(ingest_lock(doc.source_id))
        await fail_interrupted_uploads()
        assert await _state(db, doc.id) == ("pending", None)


@pytest.mark.parametrize("status", ["searchable", "enriching", "done", "done_partial"])
async def test_a_document_that_can_be_searched_is_left_alone(db, queue, status):
    doc = await _document(db, status)
    await fail_interrupted_uploads()
    assert await _state(db, doc.id) == (status, None)


async def test_an_upload_that_ends_while_the_queue_is_asked_is_left_alone(db, queue, monkeypatch):
    doc, asked = await _document(db), queue.zscore

    async def _ends(*args):
        async with db() as s:
            (await s.get(Document, doc.id)).graph_status = "done"
            await s.commit()
        return await asked(*args)

    monkeypatch.setattr(queue, "zscore", _ends)
    await fail_interrupted_uploads()
    assert await _state(db, doc.id) == ("done", None)


async def test_nothing_is_marked_when_the_queue_cannot_be_asked(db, queue, monkeypatch):
    class _Down:
        async def zscore(self, *_a):
            raise ConnectionError("redis is down")

    doc = await _document(db)
    monkeypatch.setattr(pool, "_pool", _Down())
    with pytest.raises(ConnectionError):
        await fail_interrupted_uploads()
    assert await _state(db, doc.id) == ("pending", None)


async def test_a_folder_ingest_that_is_still_indexing_is_left_alone(db, ingest, queue, monkeypatch):  # noqa: F811
    """The summaries of a book take longer than ten minutes, and its row does not change meanwhile."""
    seen = []

    class _Slow(FakeES):
        async def index_segments(self, chunks, title, document_id=None):
            await _unchanged_for(db, document_id, 60)
            await fail_interrupted_uploads()
            seen.append(await _state(db, document_id))
            await super().index_segments(chunks, title, document_id)

    monkeypatch.setattr(pipeline, "ElasticsearchStore", _Slow)
    report = await ingest(ingest.new)
    assert (report["status"], seen) == ("ingested", [("pending", None)])


@pytest.mark.parametrize("deleted", [False, True])
async def test_an_upload_that_waits_for_its_turn_is_left_alone(db, ingest, queue, monkeypatch, tmp_path, deleted):  # noqa: F811
    """Without a worker, the api reads two uploads of a user at a time."""
    read = []

    class _Reads(_Embedder):
        async def embed(self, texts):
            read.extend(texts)
            return await super().embed(texts)

    monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Reads())
    monkeypatch.setattr(upload_jobs, "INTERRUPTED_AFTER", timedelta(seconds=1.5))
    doc = await _document(db, minutes=0)
    staged = tmp_path / "upload_1" / doc.source_id
    staged.parent.mkdir(parents=True)
    staged.write_text(TEXT, encoding="utf-8")
    places = asyncio.Semaphore(1)
    await places.acquire()
    waiting = asyncio.create_task(run_upload_ingest(
        str(staged), "anonymous", [], None, skeleton_id=str(doc.id), semaphore=places))

    for _ in range(5):
        await asyncio.sleep(0.4)
        await fail_interrupted_uploads()
    assert await _state(db, doc.id) == ("pending", None)

    if deleted:
        await delete_document(doc.id)
    places.release()
    assert await waiting == (None if deleted else str(doc.id))
    assert read == ([] if deleted else [TEXT])
    assert not places.locked()  # the place is free for the next one


async def test_the_sign_that_an_upload_waits_ends_with_the_waiting(monkeypatch):
    """The database driver can turn a cancel into an error of its own. The sign went on then, and
    this upload was never found when its ingest was cut off later."""
    class _Database:
        async def __aenter__(self):
            touches.append(1)
            if len(touches) == 3:
                raise asyncio.CancelledError  # so that a failure of this test ends
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                raise ConnectionError("connection was closed in the middle of operation") from None

        async def __aexit__(self, *_exc):
            pass

    touches = []
    monkeypatch.setattr(upload_jobs, "AsyncSessionLocal", _Database)
    monkeypatch.setattr(upload_jobs, "INTERRUPTED_AFTER", timedelta(seconds=0.03))
    places = asyncio.Semaphore(0)
    asyncio.get_running_loop().call_later(0.03, places.release)  # while the first touch is under way
    async with upload_jobs._turn(places, str(uuid.uuid4())):
        await asyncio.sleep(0.2)
    assert len(touches) == 1


async def test_the_api_looks_for_them_as_long_as_it_runs(monkeypatch):
    """What a restart has cut off is not ten minutes old at that moment, and there may be
    no worker to look later. The api starts without waiting for it and in spite of it."""
    looked = []

    async def _look():
        looked.append(1)
        if len(looked) == 1:
            raise ConnectionError("redis is down")

    async def _nothing(*_a):
        pass

    monkeypatch.setattr(upload_jobs, "fail_interrupted_uploads", _look)
    monkeypatch.setattr(upload_jobs, "INTERRUPTED_AFTER", timedelta(seconds=0.05))
    for name in ("check_embedding_dims_at_startup", "init_pool", "create_adapter_tables", "close_pool"):
        monkeypatch.setattr(main, name, _nothing)
    for name in ("validate_settings", "init_langfuse", "init_phoenix", "langfuse_flush"):
        monkeypatch.setattr(main, name, lambda *_a: None)
    loading = []
    monkeypatch.setattr(main, "load_in_background", lambda: loading.append("reranker"))
    monkeypatch.setattr(main, "mcp", SimpleNamespace(session_manager=SimpleNamespace(run=AsyncExitStack)))

    async with main.lifespan(main.app):
        assert (looked, loading) == ([], ["reranker"])
        async with asyncio.timeout(10):
            while len(looked) < 3:
                await asyncio.sleep(0.01)
    after = len(looked)
    await asyncio.sleep(0.2)
    assert len(looked) == after


async def test_the_worker_looks_every_ten_minutes(db, queue):
    doc = await _document(db)
    [job] = WorkerSettings.cron_jobs
    assert job.minute == {0, 10, 20, 30, 40, 50}
    await job.coroutine({})
    assert (await _state(db, doc.id))[0] == "failed"
