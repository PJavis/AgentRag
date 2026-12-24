"""Remove what Elasticsearch still holds of documents and chats that Postgres no longer
has: passages, the facts extracted from them, and what was remembered of a chat.

It stays searchable, and no delete can reach it any more. It comes from

- Elasticsearch being down while an account or a chat was deleted (the api logs
  what is left and the name of this script), or a document before 2026-12-23;
- re-ingesting a changed file before 2026-12-23, which gave it a new document id
  and left the old version's segments: a superseded dose next to the corrected one.

    uv run python scripts/ops/backfill_document_ids.py --apply    # first, see below
    uv run python scripts/ops/purge_orphan_segments.py            # dry run
    uv run python scripts/ops/purge_orphan_segments.py --apply

Segments from before 2026-11-09 have no `document_id`. backfill_document_ids.py gives
them one, so run it first. Those that still have none are removed here if no document
has or had their title; the others are not touched. Facts have one since 2026-12-24;
older ones are removed when no document has their file name.

An index is refused when more than half of what it holds looks orphaned, because that
is what a wrong POSTGRES_* looks like (--force overrides). The others are cleaned all
the same, and the exit code is 1.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


WITHOUT_ID = {"bool": {"must_not": [{"exists": {"field": "document_id"}}]}}


async def _whole(client, index: str, field: str) -> str:
    """In an index made by migrate_structmem_indices.py an id is text, which cannot be
    listed. The keyword field below it can."""
    below = await client.indices.get_field_mapping(index=index, fields=f"{field}.keyword")
    return f"{field}.keyword" if any(i["mappings"] for i in below.values()) else field


async def _indexed(client, index: str, key: str, query: dict | None = None) -> dict[str, dict]:
    """Value of `key` -> {"entries": n, "title": one of its titles}."""
    found: dict[str, dict] = {}
    after: dict = {}
    while True:
        resp = await client.search(index=index, size=0, query=query, aggs={"docs": {
            "composite": {"size": 500, "sources": [{"id": {"terms": {"field": key}}}], **after},
            "aggs": {"title": {"top_hits": {"size": 1, "_source": ["document_title"]}}},
        }})
        agg = resp["aggregations"]["docs"]
        for bucket in agg["buckets"]:
            top = bucket["title"]["hits"]["hits"][0]["_source"]
            found[bucket["key"]["id"]] = {"entries": bucket["doc_count"], "title": top.get("document_title")}
        if "after_key" not in agg:
            return found
        after = {"after": agg["after_key"]}


async def purge(apply: bool, force: bool = False) -> dict:
    from sqlalchemy import select

    from src.agentrag.config import settings
    from src.agentrag.database import AsyncSessionLocal
    from src.agentrag.database.models import Conversation, Document
    from src.agentrag.graph.structmem_service import StructMemService
    from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore
    from src.agentrag.services.document_service import owners_of_titles

    store = ElasticsearchStore()
    client = store.client
    # Index first: a document's row is committed before its segments, so one
    # ingested between the two reads cannot look orphaned.
    indexed: dict[str, list[tuple[str, str, dict]]] = {}
    for index, field in ((store.index_name, "document_id"), (settings.STRUCTMEM_INDEX, "group_id"),
                         (settings.STRUCTMEM_INDEX, "document_id"), (settings.CHAT_MEMORY_INDEX, "conversation_id")):
        if await client.indices.exists(index=index):
            key = await _whole(client, index, field)
            indexed.setdefault(index, []).append((field, key, await _indexed(client, index, key)))
    if store.index_name not in indexed:
        return {"error": f"index {store.index_name} does not exist"}
    without_id = await _indexed(client, store.index_name, "document_title.keyword", WITHOUT_ID)
    async with AsyncSessionLocal() as session:
        rows = (await session.execute(select(Document.id, Document.source_id))).all()
        titles = await owners_of_titles(session)
        chats = (await session.scalars(select(Conversation.id))).all()
    known = {"document_id": {str(i) for i, _ in rows},
             "group_id": {StructMemService.normalize_group_id(s) for _, s in rows if s},
             "conversation_id": {str(i) for i in chats}}

    report: dict = {"applied": apply}
    refused = []
    for index, fields in indexed.items():
        report[index] = part = {"found": 0, "orphans": {}, "deleted": 0}
        queries = []
        for field, key, found in fields:
            orphans = {i: d for i, d in found.items() if i not in known[field]}
            part["found"] += len(found)
            part["orphans"] |= orphans
            queries += [{"term": {key: orphan}} for orphan in orphans]
        if index == store.index_name:
            part["found"] += len(without_id)
            part["orphans_without_id"] = {t: d["entries"] for t, d in without_id.items() if t not in titles}
            queries += [{"bool": {"filter": [{"term": {"document_title.keyword": t}}, WITHOUT_ID]}}
                        for t in part["orphans_without_id"]]
        if len(queries) * 2 > part["found"] and not force:
            part["refused"] = (f"{len(queries)} of {part['found']} look orphaned; check that POSTGRES_* points at "
                               "this index's database, or pass --force")
            refused.append(index)
            continue
        for query in queries if apply else ():
            resp = await client.delete_by_query(
                index=index, body={"query": query}, conflicts="proceed", refresh=True,
            )
            part["deleted"] += resp.get("deleted", 0)
    if refused:
        report["error"] = f"refused: {', '.join(refused)}"
    if any(report[index]["deleted"] for index in indexed):
        from src.agentrag.common.corpus_version import bump_corpus_version

        bump_corpus_version()  # cached answers may quote what was just removed
    return report


async def _run(apply: bool, force: bool) -> dict:
    from src.agentrag.ingestion.stores.elasticsearch_store import close_shared_es_client

    try:
        return await purge(apply, force)
    finally:
        await close_shared_es_client()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="delete them (default: list only)")
    ap.add_argument("--force", action="store_true", help="clean an index even when most of it looks orphaned")
    args = ap.parse_args()
    report = asyncio.run(_run(args.apply, args.force))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
