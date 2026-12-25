"""The page a passage starts on is the page a citation opens."""
from src.agentrag.ingestion.chunkers.hybrid_chunker import HybridChunker


def _pages(*contents: str) -> list[tuple]:
    chunks = [{"content": c} for c in contents]
    HybridChunker._resolve_page_numbers(chunks)
    return [(c["page_start"], c["page_end"]) for c in chunks]


def test_a_passage_that_runs_onto_the_next_page_starts_on_the_first():
    # \x00P<n>\x00 marks where page n begins.
    assert _pages("\x00P1\x00 Liều tối đa", "là 2000 mg. \x00P2\x00 Chống chỉ định", "khi eGFR < 30.") == [
        (1, 1), (1, 2), (2, 2)]


def test_a_passage_that_begins_with_a_page_starts_there():
    assert _pages("\x00P1\x00 a", " \x00P2\x00 b", "c \x00P3\x00\x00P4\x00 d") == [(1, 1), (2, 2), (2, 4)]


def test_text_without_pages_has_none():
    assert _pages("a") == [(None, None)]


def test_an_overlap_with_the_passage_before_keeps_its_page():
    # The second passage repeats the end of the first, page mark included.
    assert _pages("\x00P1\x00 a b \x00P2\x00 c", "b \x00P2\x00 c d") == [(1, 2), (1, 2)]


def test_a_repeated_heading_is_not_text_of_the_page_before():
    chunks = [{"content": "\x00P4\x00 a", "section_path": "Liều dùng"},
              {"content": "Liều dùng\n\n\x00P5\x00 b", "section_path": "Liều dùng"}]
    HybridChunker._resolve_page_numbers(chunks)
    assert (chunks[1]["page_start"], chunks[1]["page_end"]) == (5, 5)
