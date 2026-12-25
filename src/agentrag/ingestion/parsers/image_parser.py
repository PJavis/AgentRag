"""ImageParser: describe image files via a vision LLM.

Used for two scenarios:
  1. Standalone image files (.jpg, .png, .webp, …) uploaded directly.
  2. Images extracted from PDFs by PDFParser.extract_images().

The parser calls LLMGateway.vision_response() with a medical-education
system prompt and returns a text description suitable for embedding.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.agentrag.common.pictures import picture_folder
from src.agentrag.config import settings

if TYPE_CHECKING:
    from src.agentrag.services.llm_gateway import LLMGateway

logger = logging.getLogger(__name__)

_MIME_MAP: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
}

_MEDICAL_VISION_SYSTEM = """\
You are a medical image analyst creating educational content for medical students.
Describe this image with clinical precision:

1. Image type (anatomy diagram, X-ray, CT scan, MRI, histology slide, ECG, ultrasound, chart, etc.)
2. Anatomical structures or regions visible — use correct anatomical/medical terminology
3. Labels, arrows, annotations, and what they point to
4. Key educational features and findings highlighted
5. Any pathological findings if present (abnormalities, lesions, fractures, etc.)
6. Orientation or view (e.g., anteroposterior, lateral, cross-section, sagittal)

Write a clear, factual description in 3-6 sentences. Use standard medical terminology.
If this is not a medical image, describe what it shows accurately.
"""


class ImageParser:
    """Parse an image file into a searchable text description using a vision LLM."""

    def __init__(self, llm_gateway: LLMGateway) -> None:
        self._llm = llm_gateway

    async def parse(
        self,
        file_path: str,
        source_id: str,
    ) -> dict[str, Any]:
        """Parse a standalone image file. Raises when the vision model fails: the
        description is all there is to search.

        Returns:
          {
            "parsed_content": str,   # vision LLM description
            "pages": 1,
            "image_url": str,        # local URL for serving via /images/...
            "image_path": str,       # filesystem path where image is saved
          }
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {file_path}")

        mime = _MIME_MAP.get(path.suffix.lower(), "image/jpeg")
        img_bytes = path.read_bytes()

        folder = picture_folder(source_id)
        out_dir = Path(settings.IMAGE_STORAGE_DIR) / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / path.name
        dest.write_bytes(img_bytes)

        image_url = f"/images/{folder}/{path.name}"
        description = await self._ask(img_bytes, mime)
        if not description:
            raise RuntimeError("The vision model returned no description of this picture.")

        return {
            "parsed_content": description,
            "pages": 1,
            "image_url": image_url,
            "image_path": str(dest),
        }

    async def describe(
        self,
        image_bytes: bytes,
        mime: str = "image/jpeg",
        context: str = "",
    ) -> str:
        """Describe image bytes directly (used for PDF-extracted images)."""
        return await self._describe(image_bytes, mime, context)

    async def describe_batch(
        self,
        images: list[tuple[bytes, str]],  # [(bytes, mime), ...]
        context: str = "",
    ) -> list[str]:
        """Describe N images in ONE LLM call to cut RPM cost ~N×.

        The LLM is asked to return JSON like
            {"descriptions": ["desc1", "desc2", ...]}
        and we map back by index. Falls back to per-image when batch parse
        fails or returns wrong shape.
        """
        if not images:
            return []
        if len(images) == 1:
            return [await self._describe(images[0][0], images[0][1], context)]
        try:
            descs = await self._llm.vision_response_batch(
                system_prompt=_MEDICAL_VISION_SYSTEM,
                text_prompt=(
                    f"Document context: {context}\n\n"
                    "Describe EACH image separately. Return JSON: "
                    '{"descriptions": ["<desc 1>", "<desc 2>", ...]}'
                ),
                images=images,
                task="vision",
            )
            if isinstance(descs, list) and len(descs) == len(images) and all(
                isinstance(d, str) and d.strip() for d in descs
            ):
                return descs
            logger.warning(
                "describe_batch: parse mismatch (got %d, want %d) — fallback to per-image",
                len(descs) if isinstance(descs, list) else -1, len(images),
            )
        except Exception as exc:
            logger.warning("describe_batch failed: %s — fallback to per-image", exc)
        # Fallback: sequential per-image
        out: list[str] = []
        for img_bytes, mime in images:
            out.append(await self._describe(img_bytes, mime, context))
        return out

    async def _ask(self, image_bytes: bytes, mime: str, context: str = "") -> str:
        text_prompt = (
            f"Document context: {context}\n\nDescribe this image."
            if context
            else "Describe this image."
        )
        description, _latency = await self._llm.vision_response(
            system_prompt=_MEDICAL_VISION_SYSTEM,
            text_prompt=text_prompt,
            image_bytes=image_bytes,
            mime_type=mime,
            task="vision",
        )
        return description

    async def _describe(self, image_bytes: bytes, mime: str, context: str = "") -> str:
        try:
            return await self._ask(image_bytes, mime, context) or "[image — no description generated]"
        except Exception as exc:
            logger.warning("Vision description failed: %s", exc)
            return "[image — vision LLM unavailable]"
