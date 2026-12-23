"""Remove Elasticsearch segments whose document no longer exists in Postgres.

Until 2026-12-23, re-ingesting a changed file gave it a new document id and left
the old version's segments in Elasticsearch. They stayed searchable (a
superseded dose next to the corrected one) and no delete could reach them.
Re-ingest now updates in place; run this once on an index filled before that.

    uv run python scripts/ops/purge_orphan_segments.py            # dry run
    uv run python scripts/ops/purge_orphan_segments.py --apply

Segments without a `document_id` are not touched: stamp those first with
backfill_document_ids.py. Refuses to delete when more than half of the indexed
documents look orphaned, because that is what a wrong POSTGRES_* looks like
(--force overrides).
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


async def _indexed_documents(client, index: str) -> dict[str, dict]:
    """document_id -> {"segments": n, "title": one of its titles}."""
    found: dict[str, dict] = {}
    after: dict = {}
    while True:
        resp = await client.search(index=index, size=0, aggs={"docs": {
            "composite": {"size": 500, "sources": [{"id": {"terms": {"field": "document_id"}}}], **after},
            "aggs": {"title": {"top_hits": {"size": 1, "_source": ["document_title"]}}},
        }})
        agg = resp["aggregations"]["docs"]
        for bucket in agg["buckets"]:
            top = bucket["title"]["hits"]["hits"][0]["_source"]
            found[bucket["key"]["id"]] = {"segments": bucket["doc_count"], "title": top.get("document_title")}
        if "after_key" not in agg:
            return found
        after = {"after": agg["after_key"]}


async def purge(apply: bool, force: bool = False) -> dict:
    from sqlalchemy import select

    from src.agentrag.database import AsyncSessionLocal
    from src.agentrag.database.models import Document
    from src.agentrag.ingestion.stores.elasticsearch_store import ElasticsearchStore

    store = ElasticsearchStore()
    index = store.index_name
    if not await store.client.indices.exists(index=index):
        return {"index": index, "error": "index does not exist"}
    # Index first: a document's row is committed before its segments, so one
    # ingested between the two reads cannot look orphaned.
    indexed = await _indexed_documents(store.client, index)
    async with AsyncSessionLocal() as session:
        known = {str(i) for i in (await session.execute(select(Document.id))).scalars()}
    orphans = {i: d for i, d in indexed.items() if i not in known}
    report = {"index": index, "applied": False, "indexed_documents": len(indexed),
              "orphans": orphans, "deleted_segments": 0}
    if not apply or not orphans:
        return report
    if len(orphans) * 2 > len(indexed) and not force:
        report["error"] = (f"{len(orphans)} of {len(indexed)} documents look orphaned; check that "
                           "POSTGRES_* points at this index's database, or pass --force")
        return report
    for document_id in orphans:
        resp = await store.client.delete_by_query(
            index=index, body={"query": {"term": {"document_id": document_id}}},
            conflicts="proceed", refresh=True,
        )
        report["deleted_segments"] += resp.get("deleted", 0)
    report["applied"] = True
    from src.agentrag.common.corpus_version import bump_corpus_version

    bump_corpus_version()  # cached answers may quote what was just removed
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="delete them (default: list only)")
    ap.add_argument("--force", action="store_true", help="delete even when most documents look orphaned")
    args = ap.parse_args()
    report = asyncio.run(purge(args.apply, args.force))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
