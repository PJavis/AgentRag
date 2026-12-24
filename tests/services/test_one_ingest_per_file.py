"""A file is ingested once at a time.

A folder ingest was sent again after a proxy timeout while the first one was still running.
Both removed the old text and both stored the new one: every passage was there twice, in
the preview and in the search results, and every model call was paid twice.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest
from sqlalchemy import func, select, text

from src.agentrag.database.models import Document, Segment
from src.agentrag.graph import vision_jobs
from src.agentrag.ingestion import pipeline
from src.agentrag.ingestion.ingest_lock import ingest_lock
from tests.services.test_documents_without_passages import _scan, folder, queue  # noqa: F401
from tests.services.test_reingest_in_place import FakeES, _Embedder, ingest  # noqa: F401

pytestmark = pytest.mark.needs_postgres


async def _passages(db, source_id: str) -> list[str]:
    async with db() as s:
        return list(await s.scalars(
            select(Segment.content).join(Document, Document.id == Segment.document_id)
            .where(Document.source_id == source_id)))


async def _locks(db, source_id: str) -> list[tuple[str, bool]]:
    """(state of the connection, does it have the lock) of all that ask for the lock of this file."""
    async with db() as s:
        return [tuple(r) for r in await s.execute(text(
            "SELECT a.state, l.granted FROM pg_locks l JOIN pg_stat_activity a USING (pid) "
            "WHERE l.locktype = 'advisory' AND a.datname = current_database() "
            "AND (l.classid::bigint << 32 | l.objid::bigint) = hashtextextended(:name, 0) ORDER BY l.granted DESC"),
            {"name": f"ingest:{source_id}"})]


@pytest.mark.parametrize("known", [True, False])
async def test_a_file_sent_twice_is_read_and_stored_once(db, ingest, monkeypatch, known):  # noqa: F811
    read = []

    class _Slow(_Embedder):
        async def embed(self, texts):
            read.extend(texts)
            await asyncio.sleep(0.05)
            return await super().embed(texts)

    class _SlowIndex(FakeES):
        async def index_segments(self, chunks, title, document_id=None):
            await asyncio.sleep(0.05)
            await super().index_segments(chunks, title, document_id)

    if known:
        await ingest(ingest.old)
    monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Slow())
    monkeypatch.setattr(pipeline, "ElasticsearchStore", _SlowIndex)

    first, second = await asyncio.gather(ingest(ingest.new), ingest(ingest.new))

    assert sorted([first["status"], second["status"]]) == ["ingested", "skipped"]
    assert first["document_id"] == second["document_id"]
    assert read == [ingest.new]
    assert await _passages(db, ingest.source_id) == [ingest.new]
    assert FakeES.rows == [(first["document_id"], ingest.new)]


async def test_the_lock_is_free_again_when_an_ingest_is_cancelled(db, ingest, monkeypatch):  # noqa: F811
    reading = asyncio.Event()
    sessions, in_transaction = [], []

    def _session():
        sessions.append(db())
        return sessions[-1]

    class _Endless(_Embedder):
        async def embed(self, _texts):
            in_transaction.extend(s for s in sessions if s.in_transaction())
            reading.set()
            await asyncio.sleep(60)

    monkeypatch.setattr(pipeline, "AsyncSessionLocal", _session)
    monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Endless())
    first = asyncio.create_task(ingest(ingest.new))
    await reading.wait()
    second = asyncio.create_task(ingest(ingest.new))
    async with asyncio.timeout(10):
        while len(await _locks(db, ingest.source_id)) < 2:
            await asyncio.sleep(0.02)
    # Open for as long as the ingest takes, but not in a transaction: Postgres can be set
    # up to end a session that sits in one, and the lock would go with it.
    assert await _locks(db, ingest.source_id) == [("idle", True), ("active", False)]
    assert in_transaction == []
    async with ingest_lock(ingest.source_id, wait=False) as free, ingest_lock("another file", wait=False) as other:
        assert (free, other) == (False, True)

    for task in (second, first):
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Embedder())
    assert (await asyncio.wait_for(ingest(ingest.new), 5))["status"] == "ingested"
    async with asyncio.timeout(5):
        while await _locks(db, ingest.source_id):  # Postgres notices a closed connection a moment later
            await asyncio.sleep(0.02)


async def test_pictures_of_the_old_version_are_not_added_to_the_new_one(db, folder, queue, monkeypatch):  # noqa: F811
    """The picture job of the old version may be storing a description at that very moment."""
    first = await folder(_scan(grey=40))
    again: list[asyncio.Task] = []

    async def _blocked() -> bool:
        async with db() as s:
            return bool(await s.scalar(text(
                "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'")))

    class _Meanwhile(FakeES):
        async def index_segments(self, chunks, title, document_id=None):
            again.append(asyncio.create_task(folder(_scan(grey=200))))
            while not (again[0].done() or await _blocked()):
                await asyncio.sleep(0.02)
            await super().index_segments(chunks, title, document_id)

    monkeypatch.setattr(vision_jobs, "ElasticsearchStore", _Meanwhile)
    await queue.run("vision_extract")
    second = await again[0]

    assert (second["status"], second["document_id"]) == ("ingested", first["document_id"])
    assert FakeES.rows == []
    async with db() as s:
        assert await s.scalar(select(func.count()).where(Segment.document_id == uuid.UUID(first["document_id"]))) == 0
