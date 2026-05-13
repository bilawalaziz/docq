import asyncio
from typing import List
from sqlalchemy import select, text as sql_text
from rank_bm25 import BM25Okapi

from app.db.models import Document
from .base import RetrieverProtocol, ChunkResult, get_reranker
from app.db.session import AsyncSessionLocal
from app.services.embeddings import embed_texts
from app.config import settings
import structlog
from langfuse import observe

logger = structlog.get_logger(__name__)


class HybridRetriever:
    def __init__(self, vector_weight: float = 0.5, bm25_weight: float = 0.5):
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

    @observe
    async def retrieve(
        self, query: str, top_k: int = 5, filter_doc_ids: list[str] = None
    ) -> List[ChunkResult]:
        # Determine candidate multiplier for reranking
        reranker = get_reranker()
        if reranker:
            multiplier = getattr(settings, "reranker_candidate_multiplier", 2)
            fetch_k = max(
                top_k * multiplier, top_k + 1
            )  # at least a bit more than top_k
            logger.info(
                f"Reranker active, fetching {fetch_k} candidates per method for top_k={top_k}"
            )
        else:
            fetch_k = top_k * 2  # original logic: twice top_k to combine

        # embed query
        query_embedding = await asyncio.to_thread(embed_texts, [query])
        query_embedding = query_embedding[0]
        embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

        async with AsyncSessionLocal() as session:
            # --- Vector retrieval ---
            if filter_doc_ids:
                vector_where = "WHERE document_id = ANY(:filter_doc_ids)"
                vector_params = {
                    "embedding": embedding_str,
                    "top_k": fetch_k,
                    "filter_doc_ids": filter_doc_ids,
                }
            else:
                vector_where = ""
                vector_params = {
                    "embedding": embedding_str,
                    "top_k": fetch_k,
                }

            vector_sql = sql_text(f"""
                SELECT id, text, document_id,
                    1 - (embedding <=> (:embedding)::vector) AS score
                FROM document_chunks
                {vector_where}
                ORDER BY embedding <=> (:embedding)::vector
                LIMIT :top_k
            """)
            result = await session.execute(vector_sql, vector_params)
            vector_rows = result.fetchall()

            # --- BM25 retrieval ---
            if filter_doc_ids:
                bm25_sql = sql_text("""
                    SELECT id, text, document_id
                    FROM document_chunks
                    WHERE document_id = ANY(:filter_doc_ids)
                """)
                all_chunks = (
                    await session.execute(bm25_sql, {"filter_doc_ids": filter_doc_ids})
                ).fetchall()
            else:
                bm25_sql = sql_text("SELECT id, text, document_id FROM document_chunks")
                all_chunks = (await session.execute(bm25_sql)).fetchall()

            if all_chunks:
                tokenized = [row.text.split() for row in all_chunks]
                bm25 = BM25Okapi(tokenized)
                tokenized_query = query.split()
                bm25_scores = bm25.get_scores(tokenized_query)
                bm25_rows = [
                    (all_chunks[i], bm25_scores[i]) for i in range(len(all_chunks))
                ]
                bm25_rows.sort(key=lambda x: x[1], reverse=True)
                bm25_rows = bm25_rows[:fetch_k]  # keep enough candidates
            else:
                bm25_rows = []

        # --- Fusion (min‑max normalisation + weighted sum) ---
        def normalize(scores):
            if not scores:
                return []
            min_s, max_s = min(scores), max(scores)
            if max_s == min_s:
                return [1.0] * len(scores)
            return [(s - min_s) / (max_s - min_s) for s in scores]

        vector_ids = [row.id for row in vector_rows]
        vector_scores = normalize([row.score for row in vector_rows])
        bm25_ids = [row[0].id for row in bm25_rows]
        bm25_scores_norm = normalize([row[1] for row in bm25_rows])

        combined = {}
        for id_, score in zip(vector_ids, vector_scores):
            combined[id_] = combined.get(id_, 0) + self.vector_weight * score
        for id_, score in zip(bm25_ids, bm25_scores_norm):
            combined[id_] = combined.get(id_, 0) + self.bm25_weight * score

        # Build candidate list (before final top_k)
        candidate_chunks = []
        # Re‑fetch texts and doc_ids from the rows
        all_rows_map = {row.id: row for row in vector_rows}
        for row, _ in bm25_rows:
            if row.id not in all_rows_map:
                all_rows_map[row.id] = row

        for chunk_id, score in combined.items():
            row = all_rows_map.get(chunk_id)
            if row:
                candidate_chunks.append((chunk_id, row.text, row.document_id, score))

        # Sort by fused score descending
        candidate_chunks.sort(key=lambda x: x[3], reverse=True)

        # If reranker active, re‑score using cross‑encoder
        if reranker:
            # Convert to ChunkResult objects for the reranker
            chunks_for_rerank = [
                ChunkResult(
                    chunk_id=str(cid),
                    text=text,
                    score=score,
                    document_id=str(doc_id),
                )
                for cid, text, doc_id, score in candidate_chunks
            ]
            # Rerank (blocking, run in thread)
            reranked = await asyncio.to_thread(
                reranker.rerank, query, chunks_for_rerank
            )
            # Keep only top_k
            reranked = reranked[:top_k]

            # Fetch document names for the final top_k chunks
            final_ids = [c.chunk_id for c in reranked]
            doc_map = {}
            if final_ids:
                async with AsyncSessionLocal() as session:
                    doc_result = await session.execute(
                        select(Document.id, Document.filename).where(
                            Document.id.in_(final_ids)
                        )
                    )
                    for doc_id, filename in doc_result:
                        doc_map[str(doc_id)] = filename if filename else "Unknown"
            # Attach document names
            for chunk in reranked:
                chunk.document_name = doc_map.get(chunk.document_id, "Unknown")
            final_chunks = reranked
        else:
            # No reranker: just take top_k from the fused list
            final = candidate_chunks[:top_k]
            # Collect document names
            final_ids = [str(cid) for cid, _, _, _ in final]
            doc_map = {}
            if final_ids:
                async with AsyncSessionLocal() as session:
                    doc_result = await session.execute(
                        select(Document.id, Document.filename).where(
                            Document.id.in_(final_ids)
                        )
                    )
                    for doc_id, filename in doc_result:
                        doc_map[str(doc_id)] = filename if filename else "Unknown"
            final_chunks = [
                ChunkResult(
                    chunk_id=str(cid),
                    text=text,
                    score=score,
                    document_id=str(doc_id),
                    document_name=doc_map.get(str(doc_id), "Unknown"),
                )
                for cid, text, doc_id, score in final
            ]

        logger.info(
            "hybrid retrieval completed",
            query=query,
            num_results=len(final_chunks),
            reranker="on" if reranker else "off",
        )
        return final_chunks
