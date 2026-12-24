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
        text = Path(path).read_text(encoding=encoding)
        if "\0" not in text:  # UTF-16 without its mark has one beside each plain letter
            return text
    except UnicodeDecodeError:
        pass
    raise ValueError(
        "This text file is neither UTF-8 nor UTF-16 with a byte order mark. "
        "Save it as UTF-8 and add it again."
    )
