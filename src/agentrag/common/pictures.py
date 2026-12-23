"""Where a document's pictures are stored, below IMAGE_STORAGE_DIR."""
from __future__ import annotations

import hashlib


def picture_folder(source_id: str) -> str:
    """One folder per document. The folder used to be the title, which is not
    unique: a citation to one patient's "xquang" opened another patient's."""
    return hashlib.sha1(source_id.encode("utf-8")).hexdigest()[:16]
