import asyncio
from typing import List
from sqlalchemy import select, text as sql_text
from rank_bm25 import BM25Okapi

from app.db.models import Document
from .base import RetrieverProtocol, ChunkResult
from app.db.session import AsyncSessionLocal
from app.services.embeddings import embed_texts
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
        query_embedding = await asyncio.to_thread(embed_texts, [query])
        query_embedding = query_embedding[0]
        embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

        async with AsyncSessionLocal() as session:
            if filter_doc_ids:
                where_clause = "WHERE document_id = ANY(:filter_doc_ids)"
                params = {
                    "embedding": embedding_str,
                    "top_k": top_k * 2,
                    "filter_doc_ids": filter_doc_ids,
                }
            else:
                where_clause = ""
                params = {
                    "embedding": embedding_str,
                    "top_k": top_k * 2,
                }

            vector_sql = sql_text(f"""
                SELECT id, text, document_id,
                    1 - (embedding <=> (:embedding)::vector) AS score
                FROM document_chunks
                {where_clause}
                ORDER BY embedding <=> (:embedding)::vector
                LIMIT :top_k
            """)
            result = await session.execute(vector_sql, params)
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
                bm25_rows = bm25_rows[: top_k * 2]
            else:
                bm25_rows = []

        # fusion: weighted sum with min-max normalization
        # normalize scores to [0,1] per method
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

        # build dicts
        combined = {}
        for id_, score in zip(vector_ids, vector_scores):
            combined[id_] = combined.get(id_, 0) + self.vector_weight * score
        for id_, score in zip(bm25_ids, bm25_scores_norm):
            combined[id_] = combined.get(id_, 0) + self.bm25_weight * score

        # sort and pick top_k
        sorted_ids = sorted(combined, key=combined.get, reverse=True)[:top_k]

        if sorted_ids:
            doc_map = {}
            doc_result = await session.execute(
                select(Document.id, Document.filename).where(
                    Document.id.in_(sorted_ids)
                )
            )
            for doc_id, filename in doc_result:
                doc_map[str(doc_id)] = filename if filename else "Unknown"
        else:
            doc_map = {}

        final_chunks = []
        for chunk_id in sorted_ids:
            # find in vector_rows or bm25_rows
            text = None
            doc_id = None
            for row in vector_rows:
                if row.id == chunk_id:
                    text = row.text
                    doc_id = row.document_id
                    break
            if not text:
                for row, _ in bm25_rows:
                    if row.id == chunk_id:
                        text = row.text
                        doc_id = row.document_id
                        break
            if text:
                final_chunks.append(
                    ChunkResult(
                        chunk_id=str(chunk_id),
                        text=text,
                        score=combined[chunk_id],
                        document_id=str(doc_id),
                        document_name=str(doc_map.get(doc_id, "Unknown")),
                    )
                )

        logger.info(
            "hybrid retrieval completed", query=query, num_results=len(final_chunks)
        )
        return final_chunks
