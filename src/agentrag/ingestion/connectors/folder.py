"""
FolderConnector: scan thư mục cho tất cả định dạng tài liệu được hỗ trợ.
Trả về list[dict], mỗi dict là một tài liệu cho pipeline.
"""
from __future__ import annotations

import hashlib
import json
import logging

from src.agentrag.config import settings
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)

# Mapping ext → source_type
SOURCE_TYPE_BY_EXT: dict[str, str] = {
    ".md":   "markdown",
    ".txt":  "markdown",
    ".pdf":  "pdf",
    ".docx": "word",
    ".pptx": "slides",
    ".html": "html",
    ".epub": "epub",
    ".xlsx": "excel",
    ".xls":  "excel",
    ".csv":  "csv",
    # Standalone image files — described via Vision LLM and indexed as image chunks
    ".jpg":  "image",
    ".jpeg": "image",
    ".png":  "image",
    ".webp": "image",
    ".bmp":  "image",
    ".gif":  "image",
    # Audio — transcribed via Whisper, indexed as text chunks with timestamps
    ".mp3":  "audio",
    ".wav":  "audio",
    ".m4a":  "audio",
    ".ogg":  "audio",
    ".flac": "audio",
    ".aac":  "audio",
    ".opus": "audio",
}

SUPPORTED_EXTENSIONS = set(SOURCE_TYPE_BY_EXT.keys())


#: Settings that change what a PDF parse PRODUCES. Any of these differing from
#: its shipped default changes the stored representation, so it belongs in the
#: re-ingest cache key. Discovered the hard way: pointing VISION_BASE_URL at a
#: host without the configured vision model silently degraded every scanned page
#: to ~40 characters, and a re-ingest would have reported "skipped" for all of
#: them because the file bytes had not changed.
_PARSE_AFFECTING_SETTINGS = (
    "PDF_PRESERVE_TABLES",
    "PDF_OCR_FALLBACK_ENABLED",
    "PDF_OCR_LANG",
    "PDF_OCR_DPI",
    "PDF_OCR_MIN_TEXT_CHARS",
    "PDF_OCR_VISION_FALLBACK",
    "PDF_OCR_VISION_THRESHOLD",
    "VISION_PROVIDER",
    "VISION_MODEL",
    "VISION_BASE_URL",
)


def _parse_config_fingerprint() -> str:
    """Canonical string for parse-affecting settings that differ from default.

    Only non-default values are included, so an untouched deployment keeps the
    plain file hash and is never re-ingested merely because this function was
    added. Flipping a setting back to its default restores the original key.
    """
    from src.agentrag.config import Settings

    changed = {}
    for name in _PARSE_AFFECTING_SETTINGS:
        field = Settings.model_fields.get(name)
        if field is None:
            continue
        current = getattr(settings, name, None)
        if current != field.default:
            changed[name] = current
    if not changed:
        return ""
    return json.dumps(changed, sort_keys=True, default=str)


def _document_cache_key(file_path: Path, suffix: str) -> str:
    """Hash identifying a document's *stored representation*, not just its bytes.

    `save_document_and_segments` skips a document whose `content_hash` already
    matches, so this value is the re-ingest cache key. Hashing the file alone is
    wrong whenever a setting changes how the file is PARSED: the bytes are
    identical, every document reports "skipped", and the new setting silently
    never takes effect — a change that looks successful and does nothing.

    Only PDFs carry the fingerprint: every setting in
    `_PARSE_AFFECTING_SETTINGS` governs the PDF path, so mixing it into other
    source types would invalidate them for a change that cannot reach them.
    """
    return content_cache_key(file_path.read_bytes(), suffix)


def content_cache_key(data: bytes, suffix: str) -> str:
    """`_document_cache_key` for bytes already in memory. The upload path must
    use this (not a plain sha256): it is the value stored as
    `Document.content_hash`, so the upload dedupe lookup and the upload
    skeleton row only match the ingested document when both use it."""
    digest = hashlib.sha256(data)
    if suffix.lower() == ".pdf":
        fingerprint = _parse_config_fingerprint()
        if fingerprint:
            digest.update(b"|parse:" + fingerprint.encode("utf-8"))
    return digest.hexdigest()


def _of_no_interest(name: Path) -> bool:
    """What the system or an open Office program put there: nobody misses it in the search."""
    return (any(part.startswith(".") for part in name.parts) or name.name.startswith("~$")
            or name.name.lower() in ("thumbs.db", "desktop.ini"))


class FolderConnector:
    """Scan thư mục đệ quy cho tất cả định dạng được hỗ trợ."""

    def __init__(self, folder_path: str, extensions: set[str] | None = None):
        self.folder_path = Path(folder_path).resolve()
        self.extensions = extensions or SUPPORTED_EXTENSIONS
        #: Files of the last scan that cannot be read, because of their type.
        self.left_out: list[str] = []

    def list_documents(self) -> List[Dict]:
        documents: list[dict] = []
        self.left_out = []
        for path in sorted(self.folder_path.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in self.extensions:
                name = path.relative_to(self.folder_path)
                if not _of_no_interest(name):
                    self.left_out.append(str(name))
                continue
            file_path = path.resolve()
            document = {
                "source_id": str(path.relative_to(self.folder_path)),
                "title": path.stem,
                "file_path": str(file_path),
                "source_type": SOURCE_TYPE_BY_EXT.get(path.suffix.lower(), "unknown"),
            }
            try:
                # Identity of the FILE, independent of parser settings.
                # Derived artefacts that do NOT depend on the parse (the
                # contextualizer's per-chunk blurb) key on this instead, so
                # a parser-flag flip does not discard them.
                document["source_bytes_sha"] = hashlib.sha256(file_path.read_bytes()).hexdigest()
                document["content_hash"] = _document_cache_key(file_path, path.suffix.lower())
            except OSError as exc:
                document["error"] = exc  # the ingest reports it and goes on with the next file
            documents.append(document)
        if self.left_out:
            logger.warning("%d files in %s were left out, their type cannot be read: %s",
                           len(self.left_out), self.folder_path, ", ".join(self.left_out))
        return documents
