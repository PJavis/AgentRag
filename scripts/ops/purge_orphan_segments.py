"""Remove what Elasticsearch still holds of documents that Postgres no longer has:
their segments, and the facts extracted from them (StructMem memory).

They stay searchable, and no delete can reach them any more. They come from

- Elasticsearch being down while a document or an account was deleted (the api
  logs the document and the name of this script);
- re-ingesting a changed file before 2026-12-23, which gave it a new document id
  and left the old version's segments: a superseded dose next to the corrected one.

    uv run python scripts/ops/purge_orphan_segments.py            # dry run
    uv run python scripts/ops/purge_orphan_segments.py --apply

Segments without a `document_id` are not touched: stamp those first with
backfill_document_ids.py. Refuses to delete when more than half of what an index
holds looks orphaned, because that is what a wrong POSTGRES_* looks like (--force
overrides).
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


async def _indexed(client, index: str, key: str) -> dict[str, dict]:
    """Value of `key` -> {"entries": n, "title": one of its titles}."""
    found: dict[str, dict] = {}
    after: dict = {}
    while True:
        resp = await client.search(index=index, size=0, aggs={"docs": {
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
    from src.agentrag.database.models import Document
    from src.agentrag.graph.structmem_service import StructMemService
    from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore

    store = ElasticsearchStore()
    # Index first: a document's row is committed before its segments, so one
    # ingested between the two reads cannot look orphaned.
    indexed = {
        index: (key, await _indexed(store.client, index, key))
        for index, key in ((store.index_name, "document_id"), (settings.STRUCTMEM_INDEX, "group_id"))
        if await store.client.indices.exists(index=index)
    }
    if store.index_name not in indexed:
        return {"error": f"index {store.index_name} does not exist"}
    async with AsyncSessionLocal() as session:
        rows = (await session.execute(select(Document.id, Document.source_id))).all()
    known = {"document_id": {str(i) for i, _ in rows},
             "group_id": {StructMemService.normalize_group_id(s) for _, s in rows if s}}
    report: dict = {"applied": False}
    for index, (key, found) in indexed.items():
        orphans = {i: d for i, d in found.items() if i not in known[key]}
        report[index] = {"documents": len(found), "orphans": orphans, "deleted": 0}
        if len(orphans) * 2 > len(found) and not force:
            report["error"] = (f"{len(orphans)} of {len(found)} documents in {index} look orphaned; check that "
                               "POSTGRES_* points at this index's database, or pass --force")
    if not apply or report.get("error"):
        return report
    for index, (key, _) in indexed.items():
        for orphan in report[index]["orphans"]:
            resp = await store.client.delete_by_query(
                index=index, body={"query": {"term": {key: orphan}}},
                conflicts="proceed", refresh=True,
            )
            report[index]["deleted"] += resp.get("deleted", 0)
    report["applied"] = True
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
    ap.add_argument("--force", action="store_true", help="delete even when most documents look orphaned")
    args = ap.parse_args()
    report = asyncio.run(_run(args.apply, args.force))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
