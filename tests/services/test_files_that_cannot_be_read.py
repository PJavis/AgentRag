"""One bad file does not stop the others.

A folder is read in alphabetical order. A damaged PDF, a text in an old Vietnamese
encoding or a picture the vision model refuses ended the whole run with a bare 500, and
every later run stopped at the same file: whatever came after it was never ingested.
"""
from __future__ import annotations

import os
import uuid

import elastic_transport
import pytest

from src.agentrag.database.models import Document
from src.agentrag.ingestion import pipeline
from src.agentrag.ingestion.parsers.excel_parser import ExcelParser
from src.agentrag.ingestion.parsers.text_file import read_text
from src.agentrag.services import document_service, llm_gateway
from tests.adapter.test_failed_uploads import ui  # noqa: F401
from tests.services.test_deleted_during_ingest import patient  # noqa: F401
from tests.services.test_reingest_in_place import FakeES, ingest  # noqa: F401

GUIDELINE = "Liều tối đa của metformin khi eGFR 30 đến 45 là 1000 mg mỗi ngày,\nchia hai lần sau ăn."
# The same words as old Vietnamese editors saved them (code page 1258).
CP1258 = (b"Li\xea\xccu t\xf4\xeci \xf0a cu\xd2a metformin khi eGFR 30 \xf0\xea\xecn 45 la\xcc 1000 mg m\xf4\xdei nga\xcc"
          b"y,\r\nchia hai l\xe2\xccn sau \xe3n.")


@pytest.mark.parametrize("encoding, mark", [("utf-8", b""), ("utf-8-sig", b""), ("utf-16-le", b"\xff\xfe"),
                                            ("utf-16-be", b"\xfe\xff")])
def test_a_text_file_is_read_in_the_encoding_it_names(tmp_path, encoding, mark):
    path = tmp_path / "a.txt"
    path.write_bytes(mark + GUIDELINE.replace("\n", "\r\n").encode(encoding))
    assert read_text(path) == GUIDELINE


@pytest.mark.parametrize("content", [CP1258, GUIDELINE.encode("utf-16-le"), "Metformin 1000 mg".encode("utf-16-le")],
                         ids=["code page 1258", "UTF-16 without its mark", "the same, plain letters only"])
@pytest.mark.parametrize("read", [read_text, lambda path: ExcelParser().parse(str(path))], ids=["text", "table"])
def test_an_encoding_is_not_guessed(tmp_path, content, read):
    """A wrong guess puts garbled doses into the index."""
    path = tmp_path / "a.csv"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="Save it as UTF-8"):
        read(path)


@pytest.fixture
def folder(ingest, tmp_path, monkeypatch):  # noqa: F811
    """folder(name, content) puts a file between a.md and c.md, ingests the folder and
    returns the run with the report of each file under its name."""
    monkeypatch.setattr(pipeline.settings, "IMAGE_STORAGE_DIR", str(tmp_path / "images"))
    path = tmp_path / "corpus" / uuid.uuid4().hex
    path.mkdir(parents=True)
    for name in ("a.md", "c.md"):
        (path / name).write_text(f"{GUIDELINE} {uuid.uuid4()}", encoding="utf-8")

    async def _ingest(name: str | None = None, content: bytes = b"", mode: str = "async") -> tuple[dict, dict]:
        if name:
            (path / name).write_bytes(content)
        run = await pipeline.ingest_folder(str(path.parent), graph_ingest_mode=mode)
        return run, {os.path.basename(r["source_id"]): r for r in run["documents"]}

    _ingest.path = path
    return _ingest


async def _row(db, document_id: str) -> tuple[str, str | None]:
    async with db() as s:
        doc = await s.get(Document, uuid.UUID(document_id))
    return doc.graph_status, doc.graph_last_error


@pytest.mark.needs_postgres
@pytest.mark.parametrize("name, content, why", [
    ("b.pdf", b"%PDF-1.4 cut off", "Failed to open file"),
    ("b.txt", CP1258, "Save it as UTF-8"),
    ("b.csv", CP1258, "Save it as UTF-8"),
    ("b.png", b"\x89PNG", "quota exceeded"),
], ids=["pdf", "text", "table", "picture"])
async def test_the_files_after_a_bad_one_are_ingested(folder, monkeypatch, name, content, why):
    class _Refuses:
        async def vision_response(self, **_kw):
            raise RuntimeError("quota exceeded")

    monkeypatch.setattr(pipeline.settings, "VISION_PROVIDER", "ollama")
    monkeypatch.setattr(llm_gateway, "LLMGateway", _Refuses)

    run, files = await folder(name, content)

    assert (files[name]["status"], "document_id" in files[name]) == ("failed", False)
    assert why in files[name]["skip_reason"]
    # Readers see the reason. Where the server keeps its files is not for them.
    assert str(folder.path) not in files[name]["skip_reason"]
    assert {r[0] for r in FakeES.rows} == {files["a.md"]["document_id"], files["c.md"]["document_id"]}
    assert [run[k] for k in ("status", "ingested", "failed", "total")] == ["partial", 2, 1, 3]

    _, files = await folder()
    assert [f["status"] for f in files.values()] == ["skipped", "failed", "skipped"]


@pytest.mark.needs_postgres
@pytest.mark.skipif(os.geteuid() == 0, reason="root may read every file")
async def test_a_file_without_read_permission_is_named(folder):
    (folder.path / "b.md").write_text(GUIDELINE, encoding="utf-8")
    (folder.path / "b.md").chmod(0)
    _, files = await folder()
    assert [f["status"] for f in files.values()] == ["ingested", "failed", "ingested"]
    assert files["b.md"]["skip_reason"].endswith("Permission denied: 'b.md'")


@pytest.mark.needs_postgres
@pytest.mark.parametrize("broken", ["the index", "the facts"])
async def test_a_file_that_fails_after_it_was_stored_says_so_on_its_document(db, folder, monkeypatch, broken):
    """The document stayed "pending", and nobody could see why."""
    text = f"{GUIDELINE} {uuid.uuid4()}"

    class _Index(FakeES):
        async def index_segments(self, chunks, title, document_id=None):
            if broken == "the index" and chunks[0]["content"] == text:
                raise RuntimeError("the index refused it")
            await super().index_segments(chunks, title, document_id)

    class _Facts:
        normalize_group_id = staticmethod(pipeline.StructMemService.normalize_group_id)

        async def sync_chunks(self, chunks, **_kw):
            if broken == "the facts" and chunks[0]["content"] == text:
                raise RuntimeError("no answer from the model")
            return []

    monkeypatch.setattr(pipeline.settings, "STRUCTMEM_ENABLED", True)
    monkeypatch.setattr(pipeline, "ElasticsearchStore", _Index)
    monkeypatch.setattr(pipeline, "StructMemService", _Facts)

    run, files = await folder("b.md", text.encode(), mode="sync")

    assert [f["status"] for f in files.values()] == ["ingested", "failed", "ingested"]
    why = "the index refused it" if broken == "the index" else "no answer from the model"
    assert why in files["b.md"]["skip_reason"]
    assert await _row(db, files["b.md"]["document_id"]) == ("failed", why)
    assert await _row(db, files["c.md"]["document_id"]) == ("done", None)

    broken = None
    _, files = await folder(mode="sync")  # a failed document is read again
    assert [f["status"] for f in files.values()] == ["skipped", "ingested", "skipped"]
    assert await _row(db, files["b.md"]["document_id"]) == ("done", None)


@pytest.mark.needs_postgres
@pytest.mark.parametrize("server", ["embedding", "index", "index that keeps the old version"])
async def test_a_server_that_is_away_stops_the_run(folder, monkeypatch, server):
    """It is not the fault of the file. The others would be read, scans by a model that
    costs money, and would fail the same way."""
    class _Embedder:
        async def embed(self, _texts):
            raise ConnectionError("the embedding server is away")

    class _Index(FakeES):
        async def index_segments(self, *_a, **_kw):
            raise elastic_transport.ConnectionError("", errors=(OSError("the index is away"),))

        async def delete_document(self, *_a, **_kw):
            return {"segments": "error:ConnectionTimeout"} if server != "index" else {}

    if server == "embedding":
        monkeypatch.setattr(pipeline, "build_embedding_provider", lambda _s: _Embedder())
    else:
        monkeypatch.setattr(pipeline, "ElasticsearchStore", _Index)
    opened = []
    monkeypatch.setattr(pipeline, "read_text", lambda path: opened.append(path) or read_text(path))

    run, files = await folder("b.md", GUIDELINE.encode())

    assert [os.path.basename(path) for path in opened] == ["a.md"]
    assert [run[k] for k in ("status", "ingested", "failed", "total")] == ["failed", 0, 3, 3]
    assert {"embedding": "the embedding server is away", "index": "the index is away"}.get(
        server, "The search index does not answer") in run["stopped_by"]
    assert run["stopped_by"] == files["a.md"]["skip_reason"]
    assert files["b.md"]["skip_reason"] == files["c.md"]["skip_reason"] == f"Not read: {run['stopped_by']}"


@pytest.mark.needs_postgres
async def test_an_upload_in_an_old_encoding_says_what_to_do(ui):  # noqa: F811
    async with ui:
        sent = await ui.post("/sources", files={"file": ("phac-do.txt", CP1258)}, data={"type": "upload"})
        status = (await ui.get(f"/sources/{sent.json()['id']}/status")).json()
    assert (status["status"], "Save it as UTF-8" in status["message"]) == ("failed", True)


@pytest.mark.needs_postgres
@pytest.mark.parametrize("deleted", [False, True])
async def test_an_upload_that_fails_after_it_was_stored_is_logged_as_failed(ui, patient, monkeypatch, deleted):  # noqa: F811
    """The activity log said "done" when the jobs could not be queued."""
    class _NoQueue:
        async def enqueue_job(self, *_a, **_kw):
            if deleted:
                await document_service.delete_document(await patient.document())
            raise ConnectionError("redis is down")

    monkeypatch.setattr(pipeline.settings, "STRUCTMEM_ENABLED", True)
    monkeypatch.setattr(pipeline, "get_pool", lambda: _NoQueue())
    async with ui:
        await ui.post("/sources", files={"file": ("a.md", GUIDELINE.encode())}, data={"type": "upload"},
                      headers=patient.headers)
    assert sorted(await patient.events()) == (["source_uploaded"] if deleted else ["ingest_failed", "source_uploaded"])


@pytest.mark.needs_postgres
async def test_files_of_another_type_are_named(folder, caplog):
    """Old Word files were left out, and the answer was "success" with a total that did not
    count them. Whoever loads a folder of protocols believes that all of them can be searched."""
    for name in ("Phác đồ cũ.doc", "2019/Sốc phản vệ.rtf", ".DS_Store", ".git/config", "~$Phác đồ cũ.doc", "2019/Thumbs.db"):
        (folder.path / name).parent.mkdir(exist_ok=True)
        (folder.path / name).write_bytes(b"x")
    run, files = await folder()
    left_out = [f"{folder.path.name}/2019/Sốc phản vệ.rtf", f"{folder.path.name}/Phác đồ cũ.doc"]
    assert (run["left_out"], run["status"], list(files)) == (left_out, "success", ["a.md", "c.md"])
    assert [r.message for r in caplog.records if all(name in r.message for name in left_out)]
