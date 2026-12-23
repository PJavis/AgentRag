"""Pictures belong to one document. They were stored under its title, so of two
documents named "xquang" the second patient's citation opened the first one's X-ray."""
from __future__ import annotations

import uuid
from pathlib import Path

import fitz
import pytest

from src.agentrag.common.pictures import picture_folder
from src.agentrag.config import settings
from src.agentrag.database.models import Document, Project
from src.agentrag.graph import vision_jobs
from src.agentrag.ingestion.parsers.image_parser import ImageParser
from src.agentrag.ingestion.parsers.pdf_parser import PDFParser
from src.agentrag.ingestion.stores import elasticsearch_store
from src.agentrag.services import document_service


@pytest.fixture(autouse=True)
def pictures(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "IMAGE_STORAGE_DIR", str(tmp_path / "images"))
    monkeypatch.setattr(settings, "IMAGE_MIN_SIZE_BYTES", 0)
    return tmp_path / "images"


class _Vision:
    async def vision_response(self, *, image_bytes, **_kw):
        return image_bytes.decode(), 1.0


def _served(url: str) -> bytes:
    return (Path(settings.IMAGE_STORAGE_DIR) / url.removeprefix("/images/")).read_bytes()


async def test_two_uploads_with_the_same_name_keep_their_own_picture(tmp_path):
    urls = []
    for patient in ("A", "B"):
        source_id = f"{uuid.uuid4()}/xquang.jpg"
        file = tmp_path / source_id
        file.parent.mkdir()
        file.write_bytes(patient.encode())
        parsed = await ImageParser(_Vision()).parse(str(file), source_id)
        urls.append(parsed["image_url"])
    assert [_served(u) for u in urls] == [b"A", b"B"]


async def test_a_changed_file_replaces_its_picture(tmp_path):
    file = tmp_path / "xquang.jpg"
    for content in (b"old", b"new"):
        file.write_bytes(content)
        parsed = await ImageParser(_Vision()).parse(str(file), "xquang.jpg")
    assert _served(parsed["image_url"]) == b"new"


def test_figures_of_two_pdfs_with_the_same_name_are_kept_apart(tmp_path):
    seen = []
    for patient, grey in (("a", 40), ("b", 200)):
        pdf = tmp_path / f"{patient}.pdf"
        with fitz.open() as doc:
            pixels = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 60))
            pixels.set_rect(pixels.irect, (grey, grey, grey))
            doc.new_page().insert_image(fitz.Rect(0, 0, 60, 60), pixmap=pixels)
            doc.save(pdf)
        figure, = PDFParser().extract_images(str(pdf), f"{patient}/ket_qua.pdf")
        seen.append(figure)
    assert seen[0]["url"] != seen[1]["url"]
    assert [_served(f["url"]) for f in seen] == [f["bytes"] for f in seen]


@pytest.mark.needs_postgres
async def test_deleting_a_document_removes_its_pictures_only(pictures, monkeypatch, db):
    class _Store:
        async def delete_document(self, *_a, **_kw):
            return {}

    monkeypatch.setattr(elasticsearch_store, "ElasticsearchStore", _Store)
    title = f"xquang {uuid.uuid4()}"
    mine, other = (document_service.PurgeRef(str(uuid.uuid4()), title, f"{uuid.uuid4()}/xquang.jpg") for _ in range(2))
    legacy = pictures / document_service.legacy_picture_folder(title)
    for folder in (pictures / picture_folder(mine.source_id), pictures / picture_folder(other.source_id), legacy):
        folder.mkdir(parents=True)

    await document_service.purge_document_artifacts([mine])

    assert [p.name for p in pictures.iterdir()] == [picture_folder(other.source_id)]


async def test_a_picture_nobody_could_describe_is_an_error(tmp_path):
    """It was stored as "[image — vision LLM unavailable]", dropped as too short, and shown as completed."""
    class _Down:
        async def vision_response(self, **_kw):
            raise ConnectionError("vision model is down")

    file = tmp_path / "xquang.jpg"
    file.write_bytes(b"x")
    with pytest.raises(ConnectionError):
        await ImageParser(_Down()).parse(str(file), "xquang.jpg")


@pytest.mark.needs_postgres
async def test_figures_described_after_a_rename_carry_the_new_name(db, monkeypatch, tmp_path):
    """They are described in the background, minutes after the upload. That is when people rename it."""
    indexed: list[str] = []

    class _Store:
        async def index_segments(self, _chunks, title, document_id=None):
            indexed.append(title)

    class _Embedder:
        async def embed(self, texts):
            return [[0.0] for _ in texts]

    monkeypatch.setattr(vision_jobs, "ElasticsearchStore", _Store)
    monkeypatch.setattr(vision_jobs, "LLMGateway", _Vision)
    monkeypatch.setattr(vision_jobs, "build_embedding_provider", lambda _s: _Embedder())
    monkeypatch.setattr(settings, "VISION_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "VISUAL_EMBEDDING_ENABLED", False)
    figure = tmp_path / "p1_0.jpg"
    figure.write_bytes(b"Liver, sagittal view, with a cyst of 3 cm in segment IV near the falciform ligament.")
    async with db() as s:
        project = Project(name="p")
        s.add(project)
        await s.flush()
        doc = Document(id=uuid.uuid4(), project_id=project.id, title="Phác đồ 2026", source_type="pdf")
        s.add(doc)
        await s.commit()

    await vision_jobs.process_vision_job(vision_jobs.VisionExtractJob(
        document_id=doc.id, title="scan_0412",
        image_records=[{"path": str(figure), "page": 1, "mime": "image/jpeg", "url": "/images/x/p1_0.jpg"}]))

    assert indexed == ["Phác đồ 2026"]
