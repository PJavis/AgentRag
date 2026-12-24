"""A search index in memory. It evaluates the queries that deletes and the repair scripts
send, so that a test can look at what is left in it."""
from __future__ import annotations

import asyncio
import re
from types import SimpleNamespace

from elasticsearch import ApiError, BadRequestError


def _matches(row: dict, query: dict) -> bool:
    (kind, what), = query.items()
    if kind == "bool":
        should = what.get("should")
        return (all(_matches(row, q) for q in what.get("filter", []))
                and not any(_matches(row, q) for q in what.get("must_not", []))
                and (not should or any(_matches(row, q) for q in should)))
    if kind == "match_all":
        return True
    if kind == "exists":
        return row.get(what["field"]) is not None
    (field, wanted), = what.items()
    value = row.get(field.removesuffix(".keyword"))
    return value in wanted if kind == "terms" else value == wanted


class SearchIndex:
    """`SearchIndex(seg=[{"document_id": "1"}])`; `rows` holds what each index has."""

    def __init__(self, **rows: list[dict]):
        self.rows = rows
        #: Indexes that can be searched but not changed: just restarted, or the disk is full.
        self.refuses: set[str] = set()
        self.asked: list[str] = []
        #: Indexes whose ids are text with a keyword field below, as `_reindex` makes them.
        self.as_text: set[str] = set()
        self.indices = SimpleNamespace(
            exists=self._exists, put_mapping=self._put_mapping, get_field_mapping=self._get_field_mapping)

    async def _exists(self, *, index) -> bool:
        return index in self.rows

    async def _put_mapping(self, **_kw) -> None:
        pass

    async def _get_field_mapping(self, *, index, fields, **_kw):
        there = index in self.as_text or fields == "document_title.keyword"
        return {index: {"mappings": {fields: {}} if there else {}}}

    async def search(self, *, index, aggs, query=None, **_kw):
        """The one aggregation that purge_orphan_segments.py sends."""
        field = aggs["docs"]["composite"]["sources"][0]["id"]["terms"]["field"]
        if index in self.as_text and not field.endswith(".keyword"):
            raise BadRequestError(f"Fielddata is disabled on [{field}]", SimpleNamespace(status=400), {})
        groups: dict[str, list[dict]] = {}
        for row in self.rows[index]:
            value = row.get(field.removesuffix(".keyword"))
            if value is not None and (query is None or _matches(row, query)):
                groups.setdefault(value, []).append(row)
        return {"aggregations": {"docs": {"buckets": [
            {"key": {"id": key}, "doc_count": len(rows), "title": {"hits": {"hits": [{"_source": rows[0]}]}}}
            for key, rows in sorted(groups.items())]}}}

    async def close(self) -> None:
        pass

    async def count(self, *, index, query):
        return {"count": sum(_matches(row, query) for row in self.rows[index])}

    async def update_by_query(self, *, index, body=None, query=None, script=None, **_kw):
        script = script or body["script"]
        field, param = re.fullmatch(r"ctx\._source\.(\w+) = params\.(\w+)", script["source"]).groups()
        found = [row for name in index.split(",") for row in self.rows.get(name, [])
                 if _matches(row, query or body["query"])]
        for row in found:
            row[field] = script["params"][param]
        return {"updated": len(found)}

    async def delete_by_query(self, *, index, body, **_kw):
        self.asked.append(index)
        await asyncio.sleep(0.05)
        if index in self.refuses:
            raise ApiError("index has read-only-allow-delete block", SimpleNamespace(status=429), {})
        rows = self.rows.get(index, [])
        self.rows[index] = [row for row in rows if not _matches(row, body["query"])]
        return {"deleted": len(rows) - len(self.rows[index])}
