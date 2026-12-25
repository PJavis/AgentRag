from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Collection
from hashlib import sha256
from typing import Any

from elasticsearch import AsyncElasticsearch, BadRequestError, NotFoundError as ESNotFoundError

from src.agentrag.config import settings

logger = logging.getLogger(__name__)

#: What one request writes. Elasticsearch refuses a request of more than 100 MB, and a passage
#: takes 20 to 70 kB of it, by the length of its embedding.
_ENTRIES_PER_REQUEST = 500


# Process-wide AsyncElasticsearch singleton. Each new ElasticsearchStore()
# previously spun up its own aiohttp pool — when the owning script exited
# without an explicit close() the pool leaked, surfacing as the
# "Unclosed connector / Unclosed client session" RuntimeWarning. Sharing a
# single client across instances avoids that and reduces handshake overhead.
_SHARED_ES_CLIENT: AsyncElasticsearch | None = None


def _get_shared_es_client() -> AsyncElasticsearch:
    global _SHARED_ES_CLIENT
    if _SHARED_ES_CLIENT is None:
        _SHARED_ES_CLIENT = AsyncElasticsearch([settings.ELASTICSEARCH_URL])
    return _SHARED_ES_CLIENT


async def close_shared_es_client() -> None:
    """Close the shared client (call from FastAPI lifespan shutdown)."""
    global _SHARED_ES_CLIENT
    if _SHARED_ES_CLIENT is not None:
        try:
            await _SHARED_ES_CLIENT.close()
        finally:
            _SHARED_ES_CLIENT = None


def with_id(field: str, ids: list[str]) -> dict[str, Any]:
    """Query for the entries that have one of `ids`. In an index that
    scripts/migrate_structmem_indices.py made before 2026-12-24 the ids are text, cut into
    words; the whole id is in a keyword field below."""
    whole = f"{field}.keyword"
    return {"bool": {"should": [
        {"terms": {whole: ids}},
        {"bool": {"filter": [{"terms": {field: ids}}], "must_not": [{"exists": {"field": whole}}]}},
    ]}}


#: What does not say whose it is: passages from before 2026-11-09, facts from before 2026-12-24.
NO_DOCUMENT_ID: dict[str, Any] = {"bool": {"must_not": [{"exists": {"field": "document_id"}}]}}


def facts_of(group_ids: list[str], document_ids: list[str]) -> dict[str, Any]:
    """Query for the facts of these documents. A group is made from a file name, and files
    whose names come to the same share one, so a fact also names its document."""
    return {"bool": {
        "filter": [with_id("group_id", group_ids)],
        "should": [with_id("document_id", document_ids), NO_DOCUMENT_ID],
        "minimum_should_match": 1,
    }}


def _tag_filter_clauses(filters: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Build ES `terms` filter clauses for S5 domain tags + document scope.

    Inside a scoped chat turn (retrieval.context), the turn's document ids
    apply even when the caller passed no scope: summary / mindmap / tool
    helpers call the store directly, and isolation must not depend on each of
    them remembering to pass it. Outside a turn the ContextVar is None."""
    from src.agentrag.retrieval.context import get_document_scope

    turn_scope = get_document_scope()
    if turn_scope is not None and "document_ids" not in (filters or {}):
        filters = {**(filters or {}), "document_ids": turn_scope}
    if not filters:
        return []
    clauses: list[dict[str, Any]] = []
    systems = filters.get("systems") or []
    if systems:
        clauses.append({"terms": {"system_tag": list(systems)}})
    specs = filters.get("specialties") or []
    if specs:
        clauses.append({"terms": {"specialty_tag": list(specs)}})
    # Document scope — restrict to the turn's documents. A present but EMPTY
    # scope (empty notebook) matches nothing; it must not widen to the whole
    # corpus. `document_ids` is the real key: titles come from client
    # filenames, so two users' "report.pdf" share a title and a title scope
    # lets each read the other's chunks. `document_titles` stays for callers
    # that only know a title (admin routes, eval).
    for key, field in (("document_ids", "document_id"), ("document_titles", "document_title.keyword")):
        values = filters.get(key)
        if values is None:
            continue
        values = [str(v) for v in values if v]
        if values:
            clauses.append({"terms": {field: values}})
        else:
            clauses.append({"bool": {"must_not": [{"match_all": {}}]}})
    return clauses


def _raptor_exclusion_clauses() -> list[dict[str, Any]]:
    """Filter clause that hides RAPTOR summary nodes when
    RETRIEVAL_EXCLUDE_RAPTOR_SUMMARIES is on (query-time A/B, no re-ingest)."""
    if not settings.RETRIEVAL_EXCLUDE_RAPTOR_SUMMARIES:
        return []
    return [{"bool": {"must_not": [{"term": {"segment_type": "raptor_summary"}}]}}]


class ElasticsearchStore:
    def __init__(self):
        # Reuse the process-wide client so we don't leak aiohttp connectors
        # when one-shot scripts spin up multiple ES stores.
        self.client = _get_shared_es_client()
        self.index_name = settings.ELASTICSEARCH_INDEX_NAME
        # R4: unified doc memory index. `entries_index_name` and
        # `synthesis_index_name` are kept as aliases pointing at the same
        # physical index so existing call sites continue to compile; rows are
        # discriminated at query time via the `kind` keyword field.
        self.memory_doc_index = settings.STRUCTMEM_INDEX
        self.entries_index_name = settings.STRUCTMEM_INDEX
        self.synthesis_index_name = settings.STRUCTMEM_INDEX

    async def _get_index_embedding_dims(self, index_name: str) -> int | None:
        """Trả về số dims hiện tại của field embedding trong index, hoặc None nếu không có."""
        from src.agentrag.health.embedding_dims import embedding_dims_from_mapping

        try:
            mapping = await self.client.indices.get_mapping(index=index_name)
        except Exception:
            return None
        return embedding_dims_from_mapping(dict(mapping))

    async def _recreate_index_if_dims_changed(
        self, index_name: str, embedding_dims: int
    ) -> bool:
        """Refuse (raise) when the index exists with different dims.

        This used to DELETE the index — so one ingest from a process pointed at
        the wrong embedding server (e.g. bge-m3 1024-dim vs the 768-dim e5-FT
        corpus) silently wiped the whole corpus. Deleting now requires
        ES_ALLOW_INDEX_RECREATE_ON_DIM_CHANGE=true (an intentional model switch
        followed by a full re-ingest). Returns True only when it deleted."""
        from src.agentrag.config import settings as _settings
        from src.agentrag.health.embedding_dims import EmbeddingDimMismatch

        exists = await self.client.indices.exists(index=index_name)
        if not exists:
            return False
        current_dims = await self._get_index_embedding_dims(index_name)
        if current_dims is None or current_dims == embedding_dims:
            return False
        if not _settings.ES_ALLOW_INDEX_RECREATE_ON_DIM_CHANGE:
            raise EmbeddingDimMismatch(
                f"Index {index_name!r} holds {current_dims}-dim vectors but the embedder "
                f"returns {embedding_dims}. Refusing to delete the index. Fix "
                "EMBEDDING_BASE_URL, or set ES_ALLOW_INDEX_RECREATE_ON_DIM_CHANGE=true "
                "to switch models on purpose (then re-ingest everything)."
            )
        await self.client.indices.delete(index=index_name)
        return True

    async def delete_document(
        self,
        titles: Collection[str],
        document_id: str,
        *,
        group_id: str | None = None,
        stop_at_error: bool = False,
    ) -> dict[str, Any]:
        """Purge every ES doc belonging to one document across the segment,
        StructMem-memory, entity and relationship indices. Missing indices are
        ignored. Returns per-index deleted counts, or "error:<type>" for an index
        that still holds the document.

        Segments and facts are matched by `document_id`. Those without an id are
        matched by `titles`, the ones that no other document is known by, and
        facts by the StructMem `group_id`, given when no other document has the
        same one. What may be another document's is left.

        `stop_at_error` is for a caller that gives up then: an index that does
        not answer takes 10 s to say so, each of them."""
        from src.agentrag.config import settings as _settings

        by_id = with_id("document_id", [str(document_id)])
        by_title = {"terms": {"document_title.keyword": sorted(titles)}} if titles else None
        older = [{"bool": {"filter": [by_title], **NO_DOCUMENT_ID["bool"]}}] if by_title else []
        plan = [
            (self.index_name, {"bool": {"should": [by_id, *older]}}),
            (_settings.STRUCTMEM_INDEX,
             {"bool": {"should": [by_id, *([with_id("group_id", [group_id])] if group_id else older)]}}),
            # Left by the retired Graphiti version. Nothing fills them any more,
            # but an old deployment may still hold document text in them.
            (_settings.ELASTICSEARCH_ENTITY_INDEX_NAME, by_title),
            (_settings.ELASTICSEARCH_RELATIONSHIP_INDEX_NAME, by_title),
        ]
        result: dict[str, Any] = {}
        for idx, q in plan:
            if q is None:
                result[idx] = "kept: title shared with another document"
                continue
            try:
                deleted = 0
                for _ in range(3):
                    resp = await self.client.delete_by_query(
                        index=idx, body={"query": q}, conflicts="proceed",
                        refresh=True, ignore_unavailable=True,
                    )
                    deleted += resp.get("deleted", 0)
                    # An entry that something else changes meanwhile is left out.
                    if not (resp.get("version_conflicts") or resp.get("failures")):
                        break
                else:
                    raise RuntimeError("some entries could not be deleted")
                result[idx] = deleted
            except Exception as exc:
                logger.error("%s still holds document %s: %s", idx, document_id, exc)
                result[idx] = f"error:{type(exc).__name__}"
                if stop_at_error:
                    break
        return result

    async def rename_document(self, document_id: str, old_titles: Collection[str], title: str) -> None:
        """Give everything indexed for a document its new title.

        `old_titles` find segments and memory without a document id. Leave out a
        title that another document is known by: they may be its. What is found
        gets the id, because another document can have the new title one day."""
        from src.agentrag.config import settings as _settings

        should = [with_id("document_id", [document_id])]
        if old_titles:
            should.append({"bool": {
                "filter": [{"terms": {"document_title.keyword": sorted(old_titles)}}], **NO_DOCUMENT_ID["bool"]}})
        for index in (self.index_name, _settings.STRUCTMEM_INDEX):
            await self._map_document_id(index)
        await self.client.update_by_query(
            index=f"{self.index_name},{_settings.STRUCTMEM_INDEX}",
            body={
                "query": {"bool": {"should": should}},
                "script": {
                    "source": "ctx._source.document_title = params.title; ctx._source.document_id = params.id",
                    "params": {"title": title, "id": document_id},
                },
            },
            refresh=True, ignore_unavailable=True,
        )

    async def _map_document_id(self, index: str) -> None:
        """Before an id is written where there was none: Elasticsearch would guess that it is
        a text, and cut it into words."""
        try:
            await self.client.indices.put_mapping(index=index, properties={"document_id": {"type": "keyword"}})
        except ESNotFoundError:
            pass  # there is no such index yet
        except BadRequestError:
            logger.warning("document_id is a text in %s", index)  # `with_id` finds it all the same

    async def ensure_index(self, embedding_dims: int) -> None:
        await self._recreate_index_if_dims_changed(self.index_name, embedding_dims)
        exists = await self.client.indices.exists(index=self.index_name)
        if exists:
            await self._ensure_segment_fields()
            return

        mapping = {
            "settings": {
                "analysis": {
                    "analyzer": {
                        "default": {
                            "type": "standard",
                        }
                    }
                }
            },
            "mappings": {
                "properties": {
                    "content": {"type": "text"},
                    "document_title": {
                        "type": "text",
                        "fields": {"keyword": {"type": "keyword"}},
                    },
                    # Postgres Document.id — the scope / delete key (titles
                    # are client filenames and are not unique).
                    "document_id": {"type": "keyword"},
                    "section_path": {
                        "type": "text",
                        "fields": {"keyword": {"type": "keyword"}},
                    },
                    "position": {"type": "integer"},
                    "content_hash": {"type": "keyword"},
                    "segment_type": {"type": "keyword"},
                    "page_start": {"type": "integer"},
                    "page_end": {"type": "integer"},
                    "system_tag": {"type": "keyword"},
                    "specialty_tag": {"type": "keyword"},
                    "canonical_terms": {"type": "keyword"},
                    "context_text": {"type": "text"},
                    "node_level": {"type": "integer"},
                    "child_ids": {"type": "keyword"},
                    "metadata": {"type": "object", "enabled": True},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": embedding_dims,
                        "index": True,
                        "similarity": "cosine",
                    },
                    # Visual-CLIP embedding (only populated on image segments).
                    # Distinct from `embedding` because CLIP vector space ≠
                    # text-embedding space. Defaults to 512-dim
                    # (sentence-transformers/clip-ViT-B-32-multilingual-v1).
                    "image_embedding": {
                        "type": "dense_vector",
                        "dims": settings.VISUAL_EMBEDDING_DIMS,
                        "index": True,
                        "similarity": "cosine",
                    },
                }
            },
        }
        try:
            await self.client.indices.create(index=self.index_name, body=mapping)
        except Exception as exc:
            # Concurrent ingests can race the create — swallow only the
            # "already exists" outcome, raise other errors.
            msg = str(exc)
            if "resource_already_exists_exception" not in msg:
                raise
            await self._ensure_segment_fields()

    async def _ensure_segment_fields(self) -> None:
        """Add page_start, page_end, segment_type + S5 domain tags to existing index (non-destructive)."""
        try:
            await self.client.indices.put_mapping(
                index=self.index_name,
                body={
                    "properties": {
                        "document_id": {"type": "keyword"},
                        "segment_type": {"type": "keyword"},
                        "page_start": {"type": "integer"},
                        "page_end": {"type": "integer"},
                        "system_tag": {"type": "keyword"},
                        "specialty_tag": {"type": "keyword"},
                        "canonical_terms": {"type": "keyword"},
                        "context_text": {"type": "text"},
                        "node_level": {"type": "integer"},
                        "child_ids": {"type": "keyword"},
                        "image_embedding": {
                            "type": "dense_vector",
                            "dims": settings.VISUAL_EMBEDDING_DIMS,
                            "index": True,
                            "similarity": "cosine",
                        },
                    }
                },
            )
        except Exception:
            pass  # field already exists or index unavailable — safe to ignore

    async def _bulk(self, actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Send pairs of an action and its content, in as many requests as it takes. The last
        one makes all of them visible. Returns what Elasticsearch says about refused entries."""
        refused: list[dict[str, Any]] = []
        size = 2 * _ENTRIES_PER_REQUEST
        for start in range(0, len(actions), size):
            response = await self.client.bulk(
                body=actions[start : start + size], refresh=start + size >= len(actions)
            )
            if response.get("errors"):
                refused += [
                    result for item in response["items"] for result in item.values() if result.get("error")
                ]
        return refused

    async def _index(self, actions: list[dict[str, Any]]) -> None:
        """All of them, or none when something fails. The rest of a failed document would be
        found, and its next try would not see, and not replace, what is not refreshed yet."""
        try:
            refused = await self._bulk(actions)
            if refused:
                raise RuntimeError(
                    f"Elasticsearch refused {len(refused)} of {len(actions) // 2} entries: {refused[0]['error']}"
                )
        except Exception:
            try:
                await self.client.bulk(body=[{"delete": action["index"]} for action in actions[::2]], refresh=True)
            except Exception as exc:  # noqa: BLE001 — the first error says more
                logger.warning("a part of what could not be indexed may be left: %s", exc)
            raise

    async def index_segments(
        self,
        chunks: list[dict[str, Any]],
        document_title: str,
        document_id: str | None = None,
    ):
        if not chunks:
            return

        first_embedding = chunks[0].get("embedding")
        if not isinstance(first_embedding, list) or not first_embedding:
            raise ValueError("Chunks must contain non-empty embeddings before indexing")

        await self.ensure_index(len(first_embedding))

        actions = []
        for chunk in chunks:
            actions.append(
                {
                    "index": {
                        "_index": self.index_name,
                        "_id": str(uuid.uuid4()),
                    }
                }
            )
            doc_body: dict[str, Any] = {
                "content": chunk["content"],
                "embedding": chunk["embedding"],
                "document_title": document_title,
                "document_id": str(document_id) if document_id else None,
                "section_path": chunk.get("section_path"),
                "position": chunk.get("position"),
                "content_hash": chunk.get("content_hash"),
                "segment_type": chunk.get("segment_type", "text"),
                "page_start": chunk.get("page_start"),
                "page_end": chunk.get("page_end"),
                "system_tag": chunk.get("system_tag"),
                "specialty_tag": chunk.get("specialty_tag") or [],
                "canonical_terms": chunk.get("canonical_terms") or [],
                "context_text": chunk.get("context_text"),
                "node_level": chunk.get("node_level", 0),
                "child_ids": chunk.get("child_ids") or [],
                "metadata": chunk.get("metadata", {}),
            }
            # P0.2: image segments also carry a CLIP visual vector.
            if chunk.get("image_embedding"):
                doc_body["image_embedding"] = chunk["image_embedding"]
            actions.append(doc_body)

        await self._index(actions)

    async def fetch_all_segments(
        self,
        document_title: str,
        max_chunks: int = 3000,
        include_images: bool = False,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return every text segment of a document, ordered by page then
        position — the full-coverage input for whole-doc map-reduce summary.

        Paginates via search_after so it works past ES's 10k window. Image
        segments are excluded unless include_images=True.
        """
        out: list[dict[str, Any]] = []
        filter_clauses: list[dict[str, Any]] = [
            {"term": {"document_title.keyword": document_title}}
        ] + _tag_filter_clauses(filters)
        if not include_images:
            # segment_type defaults to "text"; exclude image segments.
            filter_clauses.append({"bool": {"must_not": [{"term": {"segment_type": "image"}}]}})
        sort = [
            {"page_start": {"order": "asc", "missing": "_last"}},
            {"position": {"order": "asc", "missing": "_last"}},
            {"_doc": {"order": "asc"}},
        ]
        page_size = 500
        search_after: list[Any] | None = None
        try:
            while len(out) < max_chunks:
                body: dict[str, Any] = {
                    "size": min(page_size, max_chunks - len(out)),
                    "query": {"bool": {"filter": filter_clauses}},
                    "sort": sort,
                }
                if search_after is not None:
                    body["search_after"] = search_after
                response = await self.client.search(index=self.index_name, **body)
                hits = response.get("hits", {}).get("hits", [])
                if not hits:
                    break
                out.extend(self._normalize_hits(hits, "all"))
                search_after = hits[-1].get("sort")
                if len(hits) < body["size"] or search_after is None:
                    break
        except ESNotFoundError:
            return []
        return out

    async def fetch_leaf_segments(self, document_id: str) -> list[dict[str, Any]]:
        """Raw leaf (node_level 0, non-image) segments of one document, each as
        `{"_id": <es id>, **_source}`, ordered by position. Input for the
        deferred enrichment job, which rewrites them in place by `_id`."""
        query = {
            "bool": {
                "filter": [{"term": {"document_id": str(document_id)}}],
                "must_not": [
                    {"term": {"segment_type": "image"}},
                    {"range": {"node_level": {"gt": 0}}},
                ],
            }
        }
        sort = [{"position": {"order": "asc", "missing": "_last"}}, {"_doc": {"order": "asc"}}]
        out: list[dict[str, Any]] = []
        search_after: list[Any] | None = None
        try:
            while True:
                body: dict[str, Any] = {"size": 500, "query": query, "sort": sort}
                if search_after is not None:
                    body["search_after"] = search_after
                response = await self.client.search(index=self.index_name, **body)
                hits = response.get("hits", {}).get("hits", [])
                out.extend({"_id": h["_id"], **h.get("_source", {})} for h in hits)
                search_after = hits[-1].get("sort") if hits else None
                if len(hits) < body["size"] or search_after is None:
                    break
        except ESNotFoundError:
            return []
        return out

    async def update_segments(self, updates: list[tuple[str, dict[str, Any]]]) -> int:
        """Partial-update segments by ES `_id`. Returns how many were missing
        (purged by a concurrent re-ingest); any other bulk error raises."""
        if not updates:
            return 0
        actions: list[dict[str, Any]] = []
        for seg_id, fields in updates:
            actions.append({"update": {"_index": self.index_name, "_id": seg_id}})
            actions.append({"doc": fields})
        refused = await self._bulk(actions)
        for result in refused:
            if result.get("status") != 404:
                raise RuntimeError(f"Elasticsearch segment update failed: {result['error']}")
        return len(refused)

    async def enrichment_counts(self, document_ids: list[str]) -> dict[str, dict[str, int]]:
        """Per document: leaf segments, image segments, leaves carrying a
        context_text, and RAPTOR summary nodes. Documents with no segments are
        absent. A missing index raises: an empty answer would read as "nothing
        to enrich"."""
        if not document_ids:
            return {}
        leaf = {"bool": {"must_not": [
            {"term": {"segment_type": "image"}},
            {"range": {"node_level": {"gt": 0}}},
        ]}}
        body = {
            "size": 0,
            "query": {"terms": {"document_id": [str(d) for d in document_ids]}},
            "aggs": {"docs": {
                "terms": {"field": "document_id", "size": len(document_ids)},
                "aggs": {
                    "leaves": {"filter": leaf},
                    "contextualized": {"filter": {"bool": {
                        "filter": [leaf, {"exists": {"field": "context_text"}}],
                    }}},
                    "summaries": {"filter": {"range": {"node_level": {"gt": 0}}}},
                    "images": {"filter": {"term": {"segment_type": "image"}}},
                },
            }},
        }
        resp = await self.client.search(index=self.index_name, **body)
        return {
            b["key"]: {
                "leaves": b["leaves"]["doc_count"],
                "images": b["images"]["doc_count"],
                "contextualized": b["contextualized"]["doc_count"],
                "summaries": b["summaries"]["doc_count"],
            }
            for b in resp.get("aggregations", {}).get("docs", {}).get("buckets", [])
        }

    async def delete_summary_nodes(self, document_id: str) -> int:
        """Drop a document's RAPTOR nodes (node_level > 0) so a rebuild
        replaces the tree instead of stacking a second one."""
        try:
            resp = await self.client.delete_by_query(
                index=self.index_name,
                body={"query": {"bool": {"filter": [
                    {"term": {"document_id": str(document_id)}},
                    {"range": {"node_level": {"gt": 0}}},
                ]}}},
                conflicts="proceed", refresh=True, ignore_unavailable=True,
            )
        except ESNotFoundError:
            return 0
        return int(resp.get("deleted", 0))

    async def sparse_search(
        self,
        query: str,
        top_k: int | None = None,
        document_title: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        size = top_k or settings.RETRIEVAL_TOP_K
        query_body: dict[str, Any] = {
            "multi_match": {
                "query": query,
                "fields": ["content^2", "context_text^1.5", "document_title^1.5", "section_path"],
                "type": "best_fields",
            }
        }
        filter_clauses: list[dict[str, Any]] = []
        if document_title:
            filter_clauses.append(
                {"term": {"document_title.keyword": document_title}}
            )
        filter_clauses.extend(_tag_filter_clauses(filters))
        filter_clauses.extend(_raptor_exclusion_clauses())
        if filter_clauses:
            query_body = {
                "bool": {
                    "must": [query_body],
                    "filter": filter_clauses,
                }
            }
        try:
            response = await self.client.search(
                index=self.index_name,
                size=size,
                query=query_body,
            )
        except ESNotFoundError:
            # Index not created yet (no chunks ingested) — return empty so the
            # agent can still answer with its own knowledge / structmem.
            return []
        return self._normalize_hits(response.get("hits", {}).get("hits", []), "sparse")

    async def visual_search(
        self,
        query_text: str,
        top_k: int | None = None,
        document_title: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """kNN against `image_embedding` field using CLIP text encoding of the
        query. Returns image segments whose visual content matches the query
        semantically (e.g. "X-quang phổi" → chest X-ray images even if their
        text caption is sparse)."""
        if not settings.VISUAL_EMBEDDING_ENABLED:
            return []
        try:
            from src.agentrag.ingestion.embedders.visual_embedder import VisualEmbedder
            ve = VisualEmbedder.get()
            qv = ve.embed_text(query_text)
        except Exception as exc:
            logger.warning("visual_search: embed failed: %s", exc)
            return []
        size = top_k or settings.RETRIEVAL_TOP_K
        search_body: dict[str, Any] = {
            "knn": {
                "field": "image_embedding",
                "query_vector": qv,
                "k": size,
                "num_candidates": max(50, size * 5),
            },
            "size": size,
        }
        knn_filter_clauses: list[dict[str, Any]] = [
            {"term": {"segment_type": "image"}},
        ]
        if document_title:
            knn_filter_clauses.append(
                {"term": {"document_title.keyword": document_title}}
            )
        knn_filter_clauses.extend(_tag_filter_clauses(filters))
        search_body["knn"]["filter"] = (
            knn_filter_clauses[0]
            if len(knn_filter_clauses) == 1
            else {"bool": {"filter": knn_filter_clauses}}
        )
        try:
            response = await self.client.search(index=self.index_name, **search_body)
        except ESNotFoundError:
            return []
        return self._normalize_hits(response.get("hits", {}).get("hits", []), "visual")

    async def dense_search(
        self,
        query_embedding: list[float],
        top_k: int | None = None,
        num_candidates: int | None = None,
        document_title: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        size = top_k or settings.RETRIEVAL_TOP_K
        candidates = num_candidates or settings.RETRIEVAL_NUM_CANDIDATES
        search_body: dict[str, Any] = {
            "knn": {
                "field": "embedding",
                "query_vector": query_embedding,
                "k": size,
                "num_candidates": max(candidates, size),
            },
            "size": size,
        }
        knn_filter_clauses: list[dict[str, Any]] = []
        if document_title:
            knn_filter_clauses.append(
                {"term": {"document_title.keyword": document_title}}
            )
        knn_filter_clauses.extend(_tag_filter_clauses(filters))
        knn_filter_clauses.extend(_raptor_exclusion_clauses())
        if knn_filter_clauses:
            # knn.filter accepts single clause or bool wrapper for multiple
            search_body["knn"]["filter"] = (
                knn_filter_clauses[0]
                if len(knn_filter_clauses) == 1
                else {"bool": {"filter": knn_filter_clauses}}
            )
        try:
            response = await self.client.search(index=self.index_name, **search_body)
        except ESNotFoundError:
            return []
        return self._normalize_hits(response.get("hits", {}).get("hits", []), "dense")

    async def hybrid_search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int | None = None,
        num_candidates: int | None = None,
        rrf_k: int | None = None,
        document_title: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        size = top_k or settings.RETRIEVAL_TOP_K
        sparse_hits, dense_hits = await asyncio.gather(
            self.sparse_search(
                query=query,
                top_k=size,
                document_title=document_title,
                filters=filters,
            ),
            self.dense_search(
                query_embedding=query_embedding,
                top_k=size,
                num_candidates=num_candidates,
                document_title=document_title,
                filters=filters,
            ),
        )
        return self._rrf_fuse(
            sparse_hits=sparse_hits,
            dense_hits=dense_hits,
            top_k=size,
            rrf_k=rrf_k or settings.RETRIEVAL_RRF_K,
        )

    async def get_chunks_by_hashes(
        self, content_hashes: list[str], filters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        if not content_hashes:
            return []
        try:
            response = await self.client.search(
                index=self.index_name,
                size=len(content_hashes),
                query={
                    "bool": {
                        "filter": [{"terms": {"content_hash": content_hashes}}]
                        + _tag_filter_clauses(filters)
                    }
                },
            )
        except ESNotFoundError:
            return []
        return self._normalize_hits(response.get("hits", {}).get("hits", []), "lookup")

    def _normalize_hits(
        self, hits: list[dict[str, Any]], source: str
    ) -> list[dict[str, Any]]:
        normalized = []
        for rank, hit in enumerate(hits, start=1):
            payload = hit.get("_source", {})
            normalized.append(
                {
                    "id": hit.get("_id"),
                    "score": hit.get("_score", 0.0),
                    "rank": rank,
                    "source": source,
                    "content": payload.get("content"),
                    "document_title": payload.get("document_title"),
                    "document_id": payload.get("document_id"),
                    "section_path": payload.get("section_path"),
                    "position": payload.get("position"),
                    "content_hash": payload.get("content_hash"),
                    "segment_type": payload.get("segment_type", "text"),
                    "page_start": payload.get("page_start"),
                    "page_end": payload.get("page_end"),
                    "context_text": payload.get("context_text"),
                    "node_level": payload.get("node_level", 0),
                    "metadata": payload.get("metadata", {}),
                }
            )
        return normalized

    def _rrf_fuse(
        self,
        sparse_hits: list[dict[str, Any]],
        dense_hits: list[dict[str, Any]],
        top_k: int,
        rrf_k: int,
    ) -> list[dict[str, Any]]:
        fused: dict[str, dict[str, Any]] = {}

        def apply_rrf(hits: list[dict[str, Any]], label: str) -> None:
            for hit in hits:
                doc_id = hit["id"]
                if doc_id not in fused:
                    fused[doc_id] = {
                        **hit,
                        "rrf_score": 0.0,
                        "sources": [],
                        "sparse_score": None,
                        "dense_score": None,
                    }
                fused[doc_id]["rrf_score"] += 1.0 / (rrf_k + hit["rank"])
                fused[doc_id]["sources"].append(label)
                if label == "sparse":
                    fused[doc_id]["sparse_score"] = hit["score"]
                else:
                    fused[doc_id]["dense_score"] = hit["score"]

        apply_rrf(sparse_hits, "sparse")
        apply_rrf(dense_hits, "dense")

        ranked = sorted(
            fused.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )
        for rank, item in enumerate(ranked, start=1):
            item["rank"] = rank
        return ranked[:top_k]

    # ------------------------------------------------------------------
    # StructMem — unified memory_doc index (kind ∈ {entry, synthesis})
    # ------------------------------------------------------------------

    async def _ensure_memory_doc_index(self, embedding_dims: int) -> None:
        await self._recreate_index_if_dims_changed(self.memory_doc_index, embedding_dims)
        exists = await self.client.indices.exists(index=self.memory_doc_index)
        if exists:
            await self._map_document_id(self.memory_doc_index)
            return
        mapping = {
            "settings": {"analysis": {"analyzer": {"default": {"type": "standard"}}}},
            "mappings": {
                "properties": {
                    # Discriminator — query-time filter for entry vs synthesis.
                    "kind": {"type": "keyword"},
                    # Shared fields.
                    "content": {"type": "text"},
                    "confidence": {"type": "keyword"},
                    "document_title": {
                        "type": "text",
                        "fields": {"keyword": {"type": "keyword"}},
                    },
                    "group_id": {"type": "keyword"},
                    "document_id": {"type": "keyword"},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": embedding_dims,
                        "index": True,
                        "similarity": "cosine",
                    },
                    "created_at": {"type": "date"},
                    # Entry-only fields.
                    "entry_type": {"type": "keyword"},
                    "fact_type": {"type": "keyword"},
                    "subject": {
                        "type": "text",
                        "fields": {"keyword": {"type": "keyword"}},
                    },
                    "relation_type": {"type": "keyword"},
                    "source_entity": {
                        "type": "text",
                        "fields": {"keyword": {"type": "keyword"}},
                    },
                    "target_entity": {
                        "type": "text",
                        "fields": {"keyword": {"type": "keyword"}},
                    },
                    "chunk_position": {"type": "integer"},
                    "content_hash": {"type": "keyword"},
                    "consolidated": {"type": "boolean"},
                    # Synthesis-only fields.
                    "hypothesis_type": {"type": "keyword"},
                    "supporting_entry_ids": {"type": "keyword"},
                    "entities_involved": {
                        "type": "text",
                        "fields": {"keyword": {"type": "keyword"}},
                    },
                    "reasoning": {"type": "text"},
                    "consolidation_run_id": {"type": "keyword"},
                    "source_entry_count": {"type": "integer"},
                }
            },
        }
        await self.client.indices.create(index=self.memory_doc_index, body=mapping)

    async def index_entries(self, entries: list[dict[str, Any]]) -> None:
        if not entries:
            return
        first_embedding = entries[0].get("embedding")
        if not isinstance(first_embedding, list) or not first_embedding:
            raise ValueError("Entries must contain non-empty embeddings before indexing")
        await self._ensure_memory_doc_index(len(first_embedding))

        actions: list[dict[str, Any]] = []
        for entry in entries:
            doc_id = entry.pop("_id", None) or sha256(
                entry.get("content", "").encode("utf-8")
            ).hexdigest()
            entry.setdefault("kind", "entry")
            actions.append({"index": {"_index": self.memory_doc_index, "_id": doc_id}})
            actions.append(entry)

        await self._index(actions)

    async def search_entries(
        self,
        query_embedding: list[float],
        query_text: str,
        group_ids: list[str] | None = None,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid kNN + BM25 search restricted to kind=entry, and to the documents
        with `document_ids` and `group_ids` when they are given."""
        size = top_k or settings.RETRIEVAL_TOP_K
        filters: list[dict[str, Any]] = [{"term": {"kind": "entry"}}]
        if group_ids:
            filters.append(facts_of(group_ids, document_ids))

        sparse_query: dict[str, Any] = {
            "bool": {
                "must": [{"match": {"content": {"query": query_text}}}],
                "filter": filters,
            }
        }

        try:
            sparse_resp = await self.client.search(
                index=self.memory_doc_index,
                size=size,
                query=sparse_query,
            )
            sparse_hits = self._normalize_entry_hits(
                sparse_resp.get("hits", {}).get("hits", []), "structmem"
            )
        except ESNotFoundError:
            sparse_hits = []

        knn_body: dict[str, Any] = {
            "knn": {
                "field": "embedding",
                "query_vector": query_embedding,
                "k": size,
                "num_candidates": max(settings.RETRIEVAL_NUM_CANDIDATES, size),
                "filter": filters if len(filters) > 1 else filters[0],
            },
            "size": size,
        }
        try:
            dense_resp = await self.client.search(index=self.memory_doc_index, **knn_body)
            dense_hits = self._normalize_entry_hits(
                dense_resp.get("hits", {}).get("hits", []), "structmem"
            )
        except ESNotFoundError:
            dense_hits = []

        return self._rrf_fuse_entries(sparse_hits, dense_hits, size, settings.RETRIEVAL_RRF_K)

    async def get_entries_by_chunk_position(
        self,
        group_id: str,
        document_id: str,
        chunk_positions: list[int],
    ) -> list[dict[str, Any]]:
        """Lấy tất cả entries tại các chunk positions cho trước (dùng trong consolidation)."""
        if not chunk_positions:
            return []
        try:
            response = await self.client.search(
                index=self.memory_doc_index,
                size=1000,
                query={
                    "bool": {
                        "filter": [
                            {"term": {"kind": "entry"}},
                            facts_of([group_id], [document_id]),
                            {"terms": {"chunk_position": chunk_positions}},
                        ]
                    }
                },
            )
        except ESNotFoundError:
            return []
        hits = response.get("hits", {}).get("hits", [])
        return [hit.get("_source", {}) for hit in hits]

    async def get_unconsolidated_entries(
        self,
        group_id: str,
        document_id: str,
        max_size: int = 500,
    ) -> list[dict[str, Any]]:
        """Trả về entries chưa consolidate của một document."""
        try:
            response = await self.client.search(
                index=self.memory_doc_index,
                size=max_size,
                sort=[{"chunk_position": "asc"}],
                query={
                    "bool": {
                        "filter": [
                            {"term": {"kind": "entry"}},
                            facts_of([group_id], [document_id]),
                            {"term": {"consolidated": False}},
                        ]
                    }
                },
            )
        except ESNotFoundError:
            return []
        hits = response.get("hits", {}).get("hits", [])
        return [{"_id": h["_id"], **h.get("_source", {})} for h in hits]

    async def mark_entries_consolidated(self, entry_ids: list[str]) -> None:
        """Bulk update consolidated=True cho danh sách entry ids."""
        if not entry_ids:
            return
        actions: list[dict[str, Any]] = []
        for eid in entry_ids:
            actions.append({"update": {"_index": self.memory_doc_index, "_id": eid}})
            actions.append({"doc": {"consolidated": True}})
        # Refreshed: a delete skips what has changed since the last refresh, so the facts
        # of a document deleted within that second stayed in the memory.
        await self.client.bulk(body=actions, refresh=True)

    def _normalize_entry_hits(
        self, hits: list[dict[str, Any]], source: str
    ) -> list[dict[str, Any]]:
        normalized = []
        for rank, hit in enumerate(hits, start=1):
            payload = hit.get("_source", {})
            normalized.append(
                {
                    "id": hit.get("_id"),
                    "score": hit.get("_score", 0.0),
                    "rank": rank,
                    "source": source,
                    "content": payload.get("content"),
                    "document_title": payload.get("document_title"),
                    "section_path": "structmem_entries",
                    "position": payload.get("chunk_position"),
                    "content_hash": payload.get("content_hash"),
                    "metadata": {
                        "entry_type": payload.get("entry_type"),
                        "group_id": payload.get("group_id"),
                        "chunk_position": payload.get("chunk_position"),
                        "relation_type": payload.get("relation_type"),
                        "source_entity": payload.get("source_entity"),
                        "target_entity": payload.get("target_entity"),
                    },
                }
            )
        return normalized

    def _rrf_fuse_entries(
        self,
        sparse_hits: list[dict[str, Any]],
        dense_hits: list[dict[str, Any]],
        top_k: int,
        rrf_k: int,
    ) -> list[dict[str, Any]]:
        fused: dict[str, dict[str, Any]] = {}
        for hits in (sparse_hits, dense_hits):
            for hit in hits:
                doc_id = hit["id"]
                if doc_id not in fused:
                    fused[doc_id] = {**hit, "rrf_score": 0.0}
                fused[doc_id]["rrf_score"] += 1.0 / (rrf_k + hit["rank"])
        ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
        for rank, item in enumerate(ranked, start=1):
            item["rank"] = rank
        return ranked[:top_k]

    # ------------------------------------------------------------------
    # StructMem — synthesis rows (kind=synthesis on unified memory_doc)
    # ------------------------------------------------------------------

    async def index_synthesis(self, synthesis_docs: list[dict[str, Any]]) -> None:
        if not synthesis_docs:
            return
        first_embedding = synthesis_docs[0].get("embedding")
        if not isinstance(first_embedding, list) or not first_embedding:
            raise ValueError("Synthesis docs must contain non-empty embeddings before indexing")
        await self._ensure_memory_doc_index(len(first_embedding))

        actions: list[dict[str, Any]] = []
        for doc in synthesis_docs:
            doc_id = doc.pop("_id", None) or sha256(
                doc.get("content", "").encode("utf-8")
            ).hexdigest()
            doc.setdefault("kind", "synthesis")
            actions.append({"index": {"_index": self.memory_doc_index, "_id": doc_id}})
            actions.append(doc)

        await self._index(actions)

    async def search_synthesis(
        self,
        query_embedding: list[float],
        query_text: str,
        group_ids: list[str] | None = None,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """The same restricted to kind=synthesis."""
        size = top_k or max(settings.RETRIEVAL_TOP_K // 2, 3)
        filters: list[dict[str, Any]] = [{"term": {"kind": "synthesis"}}]
        if group_ids:
            filters.append(facts_of(group_ids, document_ids))

        sparse_query: dict[str, Any] = {
            "bool": {
                "must": [{"match": {"content": {"query": query_text}}}],
                "filter": filters,
            }
        }

        try:
            sparse_resp = await self.client.search(
                index=self.memory_doc_index,
                size=size,
                query=sparse_query,
            )
            sparse_hits = self._normalize_synthesis_hits(
                sparse_resp.get("hits", {}).get("hits", [])
            )
        except ESNotFoundError:
            sparse_hits = []

        knn_body: dict[str, Any] = {
            "knn": {
                "field": "embedding",
                "query_vector": query_embedding,
                "k": size,
                "num_candidates": max(settings.RETRIEVAL_NUM_CANDIDATES, size),
                "filter": filters if len(filters) > 1 else filters[0],
            },
            "size": size,
        }
        try:
            dense_resp = await self.client.search(index=self.memory_doc_index, **knn_body)
            dense_hits = self._normalize_synthesis_hits(dense_resp.get("hits", {}).get("hits", []))
        except ESNotFoundError:
            dense_hits = []

        return self._rrf_fuse_entries(sparse_hits, dense_hits, size, settings.RETRIEVAL_RRF_K)

    def _normalize_synthesis_hits(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized = []
        for rank, hit in enumerate(hits, start=1):
            payload = hit.get("_source", {})
            normalized.append(
                {
                    "id": hit.get("_id"),
                    "score": hit.get("_score", 0.0),
                    "rank": rank,
                    "source": "synthesis",
                    "content": payload.get("content"),
                    "document_title": payload.get("document_title"),
                    "section_path": "structmem_synthesis",
                    "position": None,
                    "content_hash": hit.get("_id"),
                    "metadata": {
                        "hypothesis_type": payload.get("hypothesis_type"),
                        "group_id": payload.get("group_id"),
                        "entities_involved": payload.get("entities_involved"),
                        "confidence": payload.get("confidence"),
                    },
                }
            )
        return normalized

