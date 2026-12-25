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
from src.agentrag.database.models import Document, EventLog, Project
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
        assert (await ui.post(f"/sources/{source}/retry")).json()["status"] == "completed"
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


@pytest.mark.parametrize("name, vision, why", [
    ("phim.mp4", "gemini", "not supported"), ("xquang.jpg", None, "vision model"), ("khong_duoi", "gemini", "not supported")])
async def test_a_file_that_cannot_be_read_is_refused_at_once(ui, monkeypatch, name, vision, why):
    """It was accepted, shown as processing, and failed later without a reason."""
    monkeypatch.setattr(settings, "VISION_PROVIDER", vision)
    async with ui:
        sent = await ui.post("/sources", files={"file": (name, b"x")}, data={"type": "upload"})
    assert sent.status_code == 415
    assert why in sent.json()["detail"]


async def test_the_reason_of_a_failure_is_shown(ui, monkeypatch):
    class _Down:
        async def embed(self, _texts):
            raise ConnectionError("embedding server is down")

    monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Down())
    async with ui:
        source, _ = await _upload(ui, f"{uuid.uuid4().hex}.md")
        status = (await ui.get(f"/sources/{source}/status")).json()
        [listed] = [row for row in (await ui.get("/sources")).json() if row["id"] == source]
    for seen in (status, listed):
        assert (seen["status"], "embedding server is down" in seen["message"]) == ("failed", True)


async def test_an_upload_keeps_the_title_it_was_given_and_its_original(ui):
    """The title came back as the file name, and after the ingest only PDFs could be opened again."""
    text = f"Liều tối đa của metformin khi eGFR 30 đến 45 là 1000 mg mỗi ngày, chia hai lần. {uuid.uuid4()}"
    async with ui:
        sent = await ui.post("/sources", files={"file": ("scan_0412.md", text.encode())},
                             data={"type": "upload", "title": "Phác đồ 1/2"})
        source = (await ui.get(f"/sources/{sent.json()['id']}")).json()
        original = await ui.get(f"/sources/{source['id']}/download")
    assert (source["status"], source["title"]) == ("completed", "Phác đồ 1/2")
    assert source["asset"]["file_path"] == "Phác đồ 1/2.md"
    assert (original.status_code, original.text) == (200, text)
    assert FakeES.titles == {"Phác đồ 1/2"}


async def test_the_activity_page_says_how_many_passages_a_file_has(ui, db):
    """It said "0 segments" for every upload."""
    async with ui:
        source, _ = await _upload(ui, f"{uuid.uuid4().hex}.md")
    async with db() as s:
        payload = await s.scalar(select(EventLog.payload).where(
            EventLog.target_id == source, EventLog.event_type == "ingest_done"))
    assert payload["segment_count"] == 1


async def test_a_file_without_readable_text_is_not_completed(ui):
    """A scan without OCR was shown as completed, and no answer ever used it."""
    async with ui:
        sent = await ui.post("/sources", files={"file": ("scan.md", b"# Scan")}, data={"type": "upload"})
        status = (await ui.get(f"/sources/{sent.json()['id']}/status")).json()
    assert (status["status"], "No readable text" in status["message"]) == ("failed", True)


async def test_the_original_of_a_file_ingested_from_the_originals_folder_opens(ui, db):
    """Such a document has an id of its own; its file is stored under the source id."""
    name = f"{uuid.uuid4()}.pdf"
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        doc = Document(id=uuid.uuid4(), project_id=project.id, title="Phác đồ", source_type="pdf", source_id=name)
        s.add(doc)
        await s.commit()
    Path(settings.ORIGINALS_DIR).mkdir(parents=True)
    (Path(settings.ORIGINALS_DIR) / name).write_bytes(b"%PDF-1.4")
    async with ui:
        original = await ui.get(f"/sources/{doc.id}/download")
    assert (original.status_code, original.content) == (200, b"%PDF-1.4")
