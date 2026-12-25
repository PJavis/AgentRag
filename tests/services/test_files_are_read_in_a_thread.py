"""Reading a file keeps nobody else waiting.

A scan takes minutes. While the worker read one, it could not renew its sign of life in the
queue: the api took it for dead, read the next upload itself, and answered nobody until that
was done.
"""
from __future__ import annotations

import asyncio
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest

from src.agentrag.config import settings
from src.agentrag.graph import graph_jobs
from src.agentrag.ingestion import pipeline
from src.agentrag.ingestion.parsers.audio_parser import AudioParser
from src.agentrag.ingestion.parsers.excel_parser import ExcelParser
from src.agentrag.ingestion.parsers.markitdown_parser import MarkItDownParser
from src.agentrag.ingestion.parsers.pdf_parser import PDFParser
from tests.services.test_deleted_during_ingest import _Extractor, indexed, memory  # noqa: F401
from tests.services.test_reingest_in_place import ingest  # noqa: F401

TEXT = "Liều tối đa của metformin khi eGFR 30 đến 45 là 1000 mg mỗi ngày, chia hai lần sau ăn."


@pytest.fixture
async def reads(monkeypatch):
    """Every parser waits until something else has run in this process meanwhile."""
    loop = asyncio.get_running_loop()

    def _read(*_args, **_kw):
        somebody_else = threading.Event()
        loop.call_soon_threadsafe(somebody_else.set)
        assert somebody_else.wait(1), "nothing else could run"
        return {"parsed_content": TEXT, "content": TEXT}

    for parser in (PDFParser, MarkItDownParser, ExcelParser, AudioParser):
        monkeypatch.setattr(parser, "parse", _read)
    monkeypatch.setattr(PDFParser, "extract_images", lambda *_a: _read() and [])


@pytest.mark.needs_postgres
@pytest.mark.parametrize("name", ["a.pdf", "a.docx", "a.xlsx", "a.mp3"])
async def test_others_are_served_while_a_file_is_read(ingest, reads, monkeypatch, tmp_path, name):  # noqa: F811
    monkeypatch.setattr(settings, "VISION_PROVIDER", "ollama")  # then the pictures of a PDF are read too
    folder = tmp_path / uuid.uuid4().hex
    folder.mkdir()
    (folder / name).write_bytes(uuid.uuid4().bytes)
    [report] = (await pipeline.ingest_folder(str(folder), graph_ingest_mode="async"))["documents"]
    assert (report["status"], report.get("skip_reason")) == ("ingested", None)


@pytest.mark.needs_postgres
@pytest.mark.parametrize("name", ["a.docx", "a.xlsx", "a.csv"])
async def test_others_are_served_while_the_job_for_the_facts_reads_it_again(  # noqa: F811
    indexed, memory, reads, monkeypatch, tmp_path, name,  # noqa: F811
):
    """It does so when the parsed text was not kept."""
    await graph_jobs.process_graph_job(graph_jobs.GraphIngestJob(
        document_id=indexed, folder_path=str(tmp_path), source_id=name, title="Phác đồ"))
    assert _Extractor.asked == 1


class _Pdf:
    """A PDF of a hundred pages, each of which takes 0.05 s."""

    pages = open = most = 0

    def __init__(self, *_a):
        _Pdf.open += 1
        _Pdf.most = max(_Pdf.most, _Pdf.open)

    def __iter__(self):
        for _ in range(100):
            time.sleep(0.05)
            _Pdf.pages += 1
            yield SimpleNamespace(get_text=lambda *_a, **_kw: TEXT, get_images=lambda **_kw: [])

    def close(self):
        _Pdf.open -= 1


@pytest.fixture
def slow_pdf(monkeypatch, tmp_path) -> Path:
    _Pdf.pages = _Pdf.open = _Pdf.most = 0
    monkeypatch.setattr(fitz, "open", _Pdf)
    monkeypatch.setattr(settings, "IMAGE_STORAGE_DIR", str(tmp_path / "images"))
    folder = tmp_path / uuid.uuid4().hex
    folder.mkdir()
    (folder / "a.pdf").write_bytes(uuid.uuid4().bytes)
    return folder / "a.pdf"


async def test_pdfs_are_read_one_at_a_time(slow_pdf):
    """PyMuPDF may not be used by two threads at once."""
    readers = [PDFParser(), PDFParser(), PDFParser()]
    tasks = [asyncio.create_task(asyncio.to_thread(*what)) for what in (
        (readers[0].parse, str(slow_pdf)), (readers[1].parse, str(slow_pdf)),
        (readers[2].extract_images, str(slow_pdf), "a.pdf"))]
    await asyncio.sleep(0.3)
    for reader in readers:
        reader.stop()
    await asyncio.gather(*tasks)
    assert (_Pdf.most, _Pdf.open) == (1, 0)


@pytest.mark.needs_postgres
@pytest.mark.parametrize("part", ["parse", "extract_images"])
async def test_a_job_that_is_cancelled_does_not_read_on(ingest, slow_pdf, monkeypatch, part):  # noqa: F811
    """When its time is up or the worker stops. A thread cannot be stopped from outside, and
    the next PDF would wait until this one is read to the end."""
    monkeypatch.setattr(settings, "VISION_PROVIDER", "ollama")
    if part == "extract_images":
        monkeypatch.setattr(PDFParser, "parse", lambda *_a: {"parsed_content": TEXT})
    job = asyncio.create_task(pipeline.ingest_folder(str(slow_pdf.parent), graph_ingest_mode="async"))
    async with asyncio.timeout(10):
        while not _Pdf.pages:
            await asyncio.sleep(0.01)
    asked = time.monotonic()
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    assert time.monotonic() - asked < 1
    async with asyncio.timeout(2):
        while _Pdf.open:
            await asyncio.sleep(0.01)
    assert _Pdf.pages < 50
