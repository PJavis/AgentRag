"""Text files, the way Windows and Excel write them."""
from __future__ import annotations

import codecs
from pathlib import Path


def read_text(path: str | Path) -> str:
    """The text of a .txt, .md or .csv file, without the mark Windows puts in front of it.

    UTF-8 and UTF-16 (called "Unicode" there) can be told apart. An older Vietnamese code page
    cannot: guessing would store wrong letters without an error, so such a file is refused.
    """
    with open(path, "rb") as file:
        mark = file.read(2)
    encoding = "utf-16" if mark in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE) else "utf-8-sig"
    try:
        return Path(path).read_text(encoding=encoding)
    except UnicodeDecodeError as exc:
        raise ValueError("This text is not saved as UTF-8. Save the file as UTF-8 and upload it again.") from exc
