"""Uploads that could not be ingested. Retry answered "requeued" and did nothing,
and a long Vietnamese file name was refused with a bare 500."""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import httpx
import pytest
from sqlalchemy import select

import main
from src.agentrag.config import settings
from src.agentrag.database.models import Document
from src.agentrag.ingestion import pipeline
from tests.services.test_reingest_in_place import FakeES, _Embedder, ingest  # noqa: F401

pytestmark = pytest.mark.needs_postgres


@pytest.fixture
def ui(ingest, tmp_path, monkeypatch):  # noqa: F811 — `ingest` replaces the search index and the models
    for name, value in {"AUTH_ENABLED": False, "UPLOAD_INGEST_VIA_WORKER": False,
                        "ORIGINALS_DIR": str(tmp_path / "originals"),
                        "UPLOAD_STAGING_DIR": str(tmp_path / "staging")}.items():
        monkeypatch.setattr(settings, name, value)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://t/on/api")


async def _upload(ui, name: str) -> tuple[str, str]:
    text = f"Liều tối đa của metformin khi eGFR 30 đến 45 là 1000 mg mỗi ngày, chia hai lần. {uuid.uuid4()}"
    sent = await ui.post("/sources", files={"file": (name, text.encode())}, data={"type": "upload"})
    assert sent.status_code == 200, sent.text
    return sent.json()["id"], text


async def _status(ui, source_id: str) -> str:
    return (await ui.get(f"/sources/{source_id}/status")).json()["status"]


async def test_retry_ingests_the_stored_file_again(ui, db, monkeypatch):
    class _Down:
        async def embed(self, _texts):
            raise ConnectionError("embedding server is down")

    async with ui:
        monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Down())
        source, text = await _upload(ui, f"{uuid.uuid4().hex}.md")
        assert await _status(ui, source) == "failed"

        monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Embedder())
        retried = await ui.post(f"/sources/{source}/retry")
        assert (retried.status_code, retried.json()["status"]) == (200, "processing")
        assert await _status(ui, source) == "completed"
        assert [row for row in FakeES.rows if text in row[1]] == [(source, text)]

        # A second click finds nothing to repeat.
        await ui.post(f"/sources/{source}/retry")
        assert len(FakeES.rows) == 1
    async with db() as s:
        rows = (await s.execute(select(Document.id).where(Document.source_id.startswith(source)))).scalars().all()
    assert [str(r) for r in rows] == [source]


async def test_retry_says_when_the_file_is_gone(ui, db):
    async with ui:
        source, _ = await _upload(ui, f"{uuid.uuid4().hex}.md")
        os.remove(Path(settings.ORIGINALS_DIR) / f"{source}.md")
        async with db() as s:
            (await s.get(Document, uuid.UUID(source))).graph_status = "failed"
            await s.commit()
        retried = await ui.post(f"/sources/{source}/retry")
    assert retried.status_code == 409
    assert "upload the file again" in retried.json()["detail"]


async def test_a_long_vietnamese_file_name_is_accepted(ui):
    name = "Hướng dẫn chẩn đoán và điều trị đái tháo đường típ 2 " * 5
    async with ui:
        source, text = await _upload(ui, f"{name.strip()}.md")
        assert await _status(ui, source) == "completed"
        title = (await ui.get(f"/sources/{source}")).json()["title"]
    assert title.startswith("Hướng dẫn chẩn đoán") and name.startswith(title)
    assert (source, text) in FakeES.rows
