"""A section of a few words is no passage of its own, but its words have to be findable."""
import hashlib

import pytest

from src.agentrag.ingestion.chunkers.hybrid_chunker import HybridChunker
from src.agentrag.ingestion.pipeline import _passages

SHORT = "# Amlodipin\n\nTối đa 10 mg mỗi ngày."
LONG = "# Losartan\n\n" + "Khởi đầu 50 mg mỗi ngày, theo dõi kali và creatinin. " * 3
OFFICE = ["word", "slides", "html", "epub", "markdown", "excel", "csv"]


def _cut(text: str, source_type: str) -> list[dict]:
    return _passages(HybridChunker(max_tokens=512, split_on_paragraphs=True).chunk(text), source_type)


@pytest.mark.parametrize("source_type", OFFICE)
@pytest.mark.parametrize("text", [f"{SHORT}\n\n{LONG}", f"{LONG}\n\n{SHORT}"], ids=["first", "last"])
def test_a_short_section_goes_into_its_neighbour(text, source_type):
    [passage] = _cut(text, source_type)
    assert passage["content"].split() == text.split()
    assert passage["section_path"] == "Losartan"
    assert passage["content_hash"] == hashlib.sha256(passage["content"].encode()).hexdigest()


def test_short_sections_become_one_passage_when_they_are_enough_together():
    text = "\n\n".join(f"# Thuốc {n}\n\nLiều {n} mg mỗi ngày." for n in range(9))
    passages = _cut(text, "slides")
    assert 1 < len(passages) < 9
    assert " ".join(p["content"] for p in passages).split() == text.split()


def test_a_file_of_a_few_words_has_no_passage():
    assert _cut("# Amlodipin\n\n10 mg", "word") == []


def test_a_pdf_is_cut_as_it_was():
    """Its text has no headings. What is short there is a scrap, and docs/eval was measured without it."""
    assert [p["section_path"] for p in _cut(f"{SHORT}\n\n{LONG}", "pdf")] == ["Losartan"]
