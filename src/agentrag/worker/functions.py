"""ARQ task functions — one per background job type.

Each function signature: async def name(ctx: dict, *, ...kwargs) -> None
ctx['redis'] is the ArqRedis pool, available for chaining jobs.

Run the worker:
    arq src.agentrag.worker.settings.WorkerSettings
"""
from __future__ import annotations

import logging
import uuid

logger = logging.getLogger(__name__)


async def graph_ingest(
    ctx: dict,
    *,
    document_id: str,
    folder_path: str,
    source_id: str,
    title: str,
    parsed_cache_path: str | None = None,
    content_hash: str | None = None,
) -> None:
    """Parse, chunk, extract StructMem entries, and index a document."""
    from src.agentrag.graph.graph_jobs import GraphIngestJob, process_graph_job

    job = GraphIngestJob(
        document_id=uuid.UUID(document_id),
        folder_path=folder_path,
        source_id=source_id,
        title=title,
        parsed_cache_path=parsed_cache_path,
        content_hash=content_hash,
    )
    await process_graph_job(job, arq_pool=ctx["redis"])


async def vision_extract(
    ctx: dict,
    *,
    document_id: str,
    title: str,
    image_records: list[dict],
    content_hash: str | None = None,
) -> None:
    """Describe PDF images via Vision LLM, then upsert image segments to PG + ES."""
    from src.agentrag.graph.vision_jobs import VisionExtractJob, process_vision_job

    job = VisionExtractJob(
        document_id=uuid.UUID(document_id),
        title=title,
        image_records=image_records or [],
        content_hash=content_hash,
    )
    await process_vision_job(job)


async def enrich_segments(
    ctx: dict,
    *,
    document_id: str,
    title: str,
    content_hash: str | None = None,
    doc_key: str | None = None,
    contextualize: bool = True,
    raptor: bool = True,
    parsed_cache_path: str | None = None,
) -> dict:
    """Contextual retrieval + RAPTOR for a document that is already searchable."""
    from src.agentrag.ingestion.enrich_jobs import EnrichJob, process_enrich_job

    return await process_enrich_job(
        EnrichJob(
            document_id=document_id,
            title=title,
            content_hash=content_hash,
            doc_key=doc_key,
            contextualize=contextualize,
            raptor=raptor,
            parsed_cache_path=parsed_cache_path,
        )
    )


async def upload_ingest(
    ctx: dict,
    *,
    file_path: str,
    user_id: str,
    notebook_ids: list[str],
    content_hash: str | None = None,
    skeleton_id: str | None = None,
) -> str | None:
    """Ingest a UI upload staged by `POST /sources` (see ingestion.upload_jobs)."""
    from src.agentrag.ingestion.upload_jobs import run_upload_ingest

    return await run_upload_ingest(
        file_path, user_id, notebook_ids or [], content_hash, skeleton_id=skeleton_id, queued=True
    )


async def interrupted_uploads(ctx: dict) -> int:
    """Cron job: uploads whose ingest was killed become "failed", which offers Retry."""
    from src.agentrag.ingestion.upload_jobs import fail_interrupted_uploads

    return await fail_interrupted_uploads()


async def consolidate(
    ctx: dict,
    *,
    group_id: str,
    document_id: str,
    trigger_chunk_count: int,
    content_hash: str | None = None,
) -> None:
    """Cross-chunk consolidation — synthesise higher-level hypotheses from buffered entries."""
    from src.agentrag.graph.consolidation_jobs import ConsolidationJob, process_consolidation_job

    job = ConsolidationJob(
        group_id=group_id,
        document_id=uuid.UUID(document_id),
        trigger_chunk_count=trigger_chunk_count,
        content_hash=content_hash,
    )
    await process_consolidation_job(job)


async def chat_memory(
    ctx: dict,
    *,
    conversation_id: str,
    user_message: str,
    assistant_message: str,
    turn_id: str,
    turn_timestamp: str,
) -> None:
    """Extract dual-perspective memory entries from a chat turn and trigger consolidation if needed.
    `turn_id` is the id of the stored answer: one that was deleted or replaced is not remembered."""
    from src.agentrag.chat.history import ConversationStore
    from src.agentrag.chat.structmem import chat_memory_service
    from src.agentrag.config import settings

    store = ConversationStore()
    if not await store.has_message(conversation_id, turn_id):
        logger.info("chat_memory: answer %s of conversation %s is gone; skipped", turn_id, conversation_id)
        return
    svc = chat_memory_service()
    await svc.process_turn(
        conversation_id=conversation_id,
        user_message=user_message,
        assistant_message=assistant_message,
        turn_id=turn_id,
        turn_timestamp=turn_timestamp,
    )
    count = await svc.count_unconsolidated(conversation_id)
    if count >= settings.CHAT_MEMORY_CONSOLIDATION_THRESHOLD:
        logger.info(
            "chat_memory: triggering consolidation for conv %s (%d unconsolidated)",
            conversation_id,
            count,
        )
        await svc.consolidate(conversation_id, turn_id)
    # Deleted or replaced while this job ran: remove what it just wrote.
    if await store.get_conversation(conversation_id) is None:
        await store.purge_artifacts([conversation_id])
    elif not await store.has_message(conversation_id, turn_id):
        await svc.forget_turn(conversation_id, turn_id)
