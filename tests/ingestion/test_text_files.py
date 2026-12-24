"""Text files as Windows writes them."""
import pytest

from src.agentrag.ingestion.parsers.text_file import read_text

TEXT = "# Liều dùng\n\nNgười cao tuổi: Metformin 1,5 g mỗi ngày.\n"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le"])
def test_the_text_comes_without_the_mark_of_windows(encoding, tmp_path):
    """With it the first heading is no heading, and search does not find the first word."""
    mark = "\ufeff" if encoding == "utf-16-le" else ""
    (tmp_path / "a.txt").write_bytes((mark + TEXT).replace("\n", "\r\n").encode(encoding))
    assert read_text(tmp_path / "a.txt") == TEXT


def test_an_old_code_page_is_refused_with_the_way_out(tmp_path):
    (tmp_path / "a.txt").write_bytes("Thuốc".encode("cp1258", "replace") + "Liều".encode("latin-1", "replace") + b"\xec\xe1")
    with pytest.raises(ValueError, match="Save the file as UTF-8 and upload it again"):
        read_text(tmp_path / "a.txt")
