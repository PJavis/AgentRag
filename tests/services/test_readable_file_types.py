"""The upload dialog offers what the server can read. It offered 13 types that always
failed, among them plain text and PowerPoint."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pytest

from src.agentrag.ingestion.connectors.folder import SUPPORTED_EXTENSIONS, FolderConnector
from src.agentrag.ingestion.parsers.markitdown_parser import MarkItDownParser
from src.agentrag.ingestion.pipeline import _MARKITDOWN_SOURCE_TYPES

DIALOG = Path("frontend/src/components/sources/steps/SourceTypeStep.tsx")


def test_the_dialog_offers_exactly_what_the_server_reads():
    offered = re.search(r'accept="([^"]+)"', DIALOG.read_text(encoding="utf-8"))[1].split(",")
    assert sorted(offered) == sorted(SUPPORTED_EXTENSIONS)


def _pptx(path: Path) -> None:
    pptx = pytest.importorskip("pptx")
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Đái tháo đường típ 2"
    slide.placeholders[1].text = "Metformin tối đa 2000 mg mỗi ngày"
    deck.save(path)


def _html(path: Path) -> None:
    path.write_text("<html><head><meta charset='utf-8'></head><body><h1>Đái tháo đường típ 2</h1>"
                    "<p>Metformin tối đa 2000 mg mỗi ngày</p></body></html>", encoding="utf-8")


def _epub(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as book:
        book.writestr("mimetype", "application/epub+zip")
        book.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
                      '<rootfiles><rootfile full-path="c.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        book.writestr("c.opf", '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="i"><metadata '
                      'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Sách</dc:title></metadata><manifest><item id="a" href="a.xhtml" '
                      'media-type="application/xhtml+xml"/></manifest><spine><itemref idref="a"/></spine></package>')
        book.writestr("a.xhtml", '<html xmlns="http://www.w3.org/1999/xhtml"><body><h1>Đái tháo đường típ 2</h1>'
                      "<p>Metformin tối đa 2000 mg mỗi ngày</p></body></html>")


@pytest.mark.parametrize("suffix, write", [(".pptx", _pptx), (".html", _html), (".epub", _epub)])
def test_slides_pages_and_books_become_text(tmp_path, suffix, write):
    write(tmp_path / f"bai{suffix}")
    document, = FolderConnector(str(tmp_path)).list_documents()
    assert document["source_type"] in _MARKITDOWN_SOURCE_TYPES
    text = MarkItDownParser().parse(document["file_path"])["parsed_content"]
    assert "# Đái tháo đường típ 2" in text and "Metformin tối đa 2000 mg mỗi ngày" in text


def test_plain_text_is_read_like_markdown(tmp_path):
    (tmp_path / "ghi-chu.txt").write_text("Metformin", encoding="utf-8")
    document, = FolderConnector(str(tmp_path)).list_documents()
    assert document["source_type"] == "markdown"
