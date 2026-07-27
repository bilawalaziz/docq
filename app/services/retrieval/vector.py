import asyncio
from typing import List
from sqlalchemy import select, text as sql_text
from app.db.models import Document
from app.db.session import AsyncSessionLocal
from app.services.embeddings import embed_texts
from app.core.logging import get_logger
from app.services.retrieval.base import ChunkResult
from app.config import settings
from langfuse import observe

logger = get_logger(__name__)

# Lazy import to avoid loading CrossEncoder if not used
_reranker = None


def _get_reranker():
    """Return a singleton reranker instance, creating it on first call."""
    global _reranker
    if _reranker is None and settings.reranker_model:
        from app.services.reranker import Reranker

        _reranker = Reranker(settings.reranker_model)
    return _reranker


class VectorRetriever:
    """Retrieves chunks only using pgvector cosine similarity, with optional cross-encoder reranking."""

    @observe
    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_doc_ids: list[str] = None,
    ) -> List[ChunkResult]:

        # Determine candidate count: if reranker is used, fetch more than top_k
        reranker = _get_reranker()
        if reranker:
            # Fetch extra candidates (2x top_k, or a custom multiplier from config)
            multiplier = getattr(settings, "reranker_candidate_multiplier", 2)
            fetch_k = max(top_k * multiplier, top_k + 1)  # at least top_k+1
            logger.info(
                f"Reranker active, fetching {fetch_k} candidates for top_k={top_k}"
            )
        else:
            fetch_k = top_k

        # embed query
        query_embedding = await asyncio.to_thread(embed_texts, [query])
        query_embedding = query_embedding[0]
        embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

        async with AsyncSessionLocal() as session:
            where_clause = ""
            params = {
                "embedding": embedding_str,
                "top_k": fetch_k,
            }

            if filter_doc_ids:
                where_clause = "WHERE document_id = ANY(:filter_doc_ids)"
                params["filter_doc_ids"] = filter_doc_ids

            sql = sql_text(f"""
                SELECT id, text, document_id, 
                        1 - (embedding <=> (:embedding)::vector) AS score
                FROM document_chunks
                {where_clause}
                ORDER BY embedding <=> (:embedding)::vector 
                LIMIT :top_k
            """)

            result = await session.execute(sql, params)
            rows = result.fetchall()

            if not rows:
                return []

            # Build doc_id -> filename mapping
            doc_ids = {row.document_id for row in rows}
            doc_map = {}
            if doc_ids:
                doc_result = await session.execute(
                    select(Document.id, Document.filename).where(
                        Document.id.in_(doc_ids)
                    )
                )
                for doc_id, filename in doc_result:
                    doc_map[str(doc_id)] = filename

        # Convert rows to ChunkResult list
        chunks = [
            ChunkResult(
                chunk_id=str(row.id),
                text=row.text,
                score=row.score,
                document_id=str(row.document_id),
                document_name=doc_map.get(str(row.document_id), "Unknown"),
                # Cosine similarity is already absolute, so here score and
                # relevance start out the same. The reranker below overwrites
                # relevance with its own calibrated figure when it runs.
                relevance=row.score,
            )
            for row in rows
        ]

        # Apply reranker if available
        if reranker:
            chunks = await asyncio.to_thread(reranker.rerank, query, chunks)
            # Keep only top_k
            chunks = chunks[:top_k]

        logger.info(
            f"Vector retrieval completed. query='{query}' num_results={len(chunks)} reranker={'on' if reranker else 'off'}"
        )
        return chunks
