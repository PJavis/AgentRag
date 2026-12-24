"""PDFParser hybrid OCR fallback — smoke tests."""
from __future__ import annotations

import io
import shutil

import pytest

from src.agentrag.ingestion.parsers import pdf_parser as P


def test_tesseract_ocr_helper_returns_empty_on_garbage_bytes():
    """Tesseract on non-image bytes — must not raise, returns empty."""
    out = P._ocr_tesseract(b"not an image", lang="eng")
    assert out == ""


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract is not installed")
def test_tesseract_ocr_helper_reads_simple_png():
    """Render a tiny PIL image with text, OCR it, expect substring match."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (320, 80), color="white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 28)
    except Exception:
        font = ImageFont.load_default()
    d.text((10, 20), "HELLO 12345", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    text = P._ocr_tesseract(buf.getvalue(), lang="eng")
    assert "HELLO" in text.upper() or "12345" in text


def test_vision_fallback_disabled_when_no_provider(monkeypatch):
    from src.agentrag.config import settings
    monkeypatch.setattr(settings, "VISION_PROVIDER", None)
    out = P._ocr_via_vision_llm(b"\x89PNG\r\n\x1a\n")
    assert out == ""


@pytest.mark.parametrize("answer", [PermissionError("401 bad key"), ""])
def test_a_page_the_vision_model_could_not_read_has_no_text(monkeypatch, answer):
    """"[image — vision LLM unavailable]" stands for "no answer". It was taken for the text
    of the page, and three such pages became a passage of the document."""
    from src.agentrag.config import settings
    from src.agentrag.services import container

    class _Gateway:
        async def vision_response(self, **_kw):
            if isinstance(answer, Exception):
                raise answer
            return answer, 1.0

    monkeypatch.setattr(settings, "VISION_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "VISION_MODEL", "m")
    monkeypatch.setattr(container, "_container", container.ServiceContainer())
    monkeypatch.setattr(container.get_container(), "_llm", _Gateway())
    assert P._ocr_via_vision_llm(b"\x89PNG\r\n\x1a\n") == ""
