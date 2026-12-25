"""A search index in memory. It evaluates the queries that deletes and the repair scripts
send, so that a test can look at what is left in it."""
from __future__ import annotations

import asyncio
import re
from datetime import datetime
from types import SimpleNamespace

from elasticsearch import ApiError, BadRequestError, NotFoundError


def _matches(row: dict, query: dict | list, as_text: bool = False) -> bool:
    if isinstance(query, list):
        return all(_matches(row, q, as_text) for q in query)
    (kind, what), = query.items()
    if kind == "bool":
        should = what.get("should") or []
        # As Elasticsearch counts them: next to a filter they are optional.
        needed = what.get("minimum_should_match", 0 if {"filter", "must"} & what.keys() else 1)
        return (_matches(row, [*what.get("filter", []), *what.get("must", [])], as_text)
                and not any(_matches(row, q, as_text) for q in what.get("must_not", []))
                and (not should or sum(_matches(row, q, as_text) for q in should) >= needed))
    if kind in ("match_all", "match"):
        return True
    if kind == "range":
        (field, limits), = what.items()
        return field in row and datetime.fromisoformat(row[field]) >= datetime.fromisoformat(limits["gte"])
    field = what["field"] if kind == "exists" else next(iter(what))
    name = field.removesuffix(".keyword")
    value = row.get(name)
    if field != name and name != "document_title" and not as_text:
        value = None  # there is no such field
    if kind == "exists":
        return value is not None
    wanted = what[field] if kind == "terms" else [what[field]]
    if as_text and field == name and isinstance(value, str):
        return any(word in wanted for word in re.findall(r"\w+", value.lower()))  # a text is cut into words
    return value in wanted


class SearchIndex:
    """`SearchIndex(seg=[{"document_id": "1"}])`; `rows` holds what each index has."""

    def __init__(self, **rows: list[dict]):
        self.rows = rows
        #: Indexes that can be searched but not changed: just restarted, or the disk is full.
        self.refuses: set[str] = set()
        self.asked: list[str] = []
        #: Called while something is being deleted.
        self.meanwhile = lambda: None
        #: Indexes whose ids are text with a keyword field below, as `_reindex` makes them.
        self.as_text: set[str] = set()
        self.indices = SimpleNamespace(exists=self._exists, get_field_mapping=self._get_field_mapping,
                                       put_mapping=self._put_mapping, refresh=self._nothing)

    async def _exists(self, *, index) -> bool:
        return index in self.rows

    async def _nothing(self, **_kw) -> None:
        pass

    async def _put_mapping(self, *, index, **_kw) -> None:
        if index not in self.rows:  # `ignore_unavailable` does not help
            raise NotFoundError(f"no such index [{index}]", SimpleNamespace(status=404), {})

    async def _get_field_mapping(self, *, index, fields, **_kw):
        there = index in self.as_text or fields == "document_title.keyword"
        return {index: {"mappings": {fields: {}} if there else {}}}

    async def search(self, *, index, aggs=None, query=None, knn=None, body=None, **_kw):
        """Without a ranking. Of aggregations it knows the one of purge_orphan_segments.py."""
        if aggs is None:
            knn = knn or (body or {}).get("knn")
            query = knn["filter"] if knn else query or body["query"]
            return {"hits": {"hits": [{"_id": row.get("_id", str(n)), "_score": 1.0, "_source": row}
                                      for n, row in enumerate(self.rows[index])
                                      if _matches(row, query, index in self.as_text)]}}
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

    async def index(self, *, index, body, **_kw) -> None:
        self.rows[index].append({"_id": f"{index}-{len(self.asked)}-{len(self.rows[index])}", **body})

    async def update(self, *, index, id, body) -> None:
        next(row for row in self.rows[index] if row["_id"] == id).update(body["doc"])

    async def bulk(self, *, body, **_kw):
        """Writes, deletes by id, and changes what `mark_entries_consolidated` marks."""
        lines = iter(body)
        for action in lines:
            (kind, where), = action.items()
            rows = self.rows[where["_index"]]
            there = next((row for row in rows if row.get("_id") == where["_id"]), None)
            if kind == "update":
                there.update(next(lines)["doc"])
                continue
            if there is not None:
                rows.remove(there)
            if kind == "index":
                rows.append({**next(lines), "_id": where["_id"]})
        return {"errors": False}

    async def count(self, *, index, query=None, body=None):
        query = query or body["query"]
        return {"count": sum(_matches(row, query, index in self.as_text) for row in self.rows[index])}

    async def update_by_query(self, *, index, body=None, query=None, script=None, **_kw):
        script = script or body["script"]
        changes = [re.fullmatch(r"\s*ctx\._source\.(\w+) = params\.(\w+)", part).groups()
                   for part in script["source"].split(";")]
        found = [row for name in index.split(",") for row in self.rows.get(name, [])
                 if _matches(row, query or body["query"])]
        for row in found:
            row.update({field: script["params"][param] for field, param in changes})
        return {"updated": len(found)}

    async def delete_by_query(self, *, index, body, **_kw):
        self.asked.append(index)
        self.meanwhile()
        await asyncio.sleep(0.05)
        if index in self.refuses:
            raise ApiError("index has read-only-allow-delete block", SimpleNamespace(status=429), {})
        rows = self.rows.get(index, [])
        self.rows[index] = [row for row in rows if not _matches(row, body["query"], index in self.as_text)]
        return {"deleted": len(rows) - len(self.rows[index])}
