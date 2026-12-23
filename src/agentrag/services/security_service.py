from __future__ import annotations

from typing import Any


class SecurityService:
    """Kiểm tra câu hỏi đầu vào và lọc kết quả tìm kiếm theo document_title."""

    def validate_chat_request(
        self,
        question: str,
        document_title: str | None,
    ) -> None:
        if not question or not question.strip():
            raise ValueError("question must be non-empty")
        if document_title is not None and not str(document_title).strip():
            raise ValueError("document_title must be non-empty when provided")

    def filter_tool_results(
        self,
        tool_output: dict[str, Any],
        document_title: str | None,
    ) -> dict[str, Any]:
        """Khi lượt chat chỉ định một tài liệu, bỏ kết quả của tài liệu khác."""
        results = tool_output.get("results")
        if not isinstance(results, list):
            return tool_output

        if document_title:
            results = [
                item for item in results
                if item.get("document_title") in (None, document_title)
            ]

        cloned = dict(tool_output)
        cloned["results"] = results
        return cloned
