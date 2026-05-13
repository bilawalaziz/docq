import asyncio
from typing import List
from sqlalchemy import select, text as sql_text
from app.db.models import Document
from app.db.session import AsyncSessionLocal
from app.services.embeddings import embed_texts
from app.core.logging import get_logger
from app.services.retrieval import ChunkResult
from langfuse import observe

logger = get_logger(__name__)


class VectorRetriever:
    """Retrieves chunks only using pgvector cosine similarity"""

    @observe
    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_doc_ids: list[str] = None,
    ) -> List[ChunkResult]:

        # embed query
        query_embedding = await asyncio.to_thread(embed_texts, [query])
        query_embedding = query_embedding[0]
        embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

        async with AsyncSessionLocal() as session:
            where_clause = ""
            params = {
                "embedding": embedding_str,
                "top_k": top_k,
            }

            if filter_doc_ids:
                where_clause = "WHERE doc_id = ANY(:filter_doc_ids)"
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

            if rows and len(rows) > 0:
                doc_ids = {row.document_id for row in rows}
                doc_map = {}
                doc_result = await session.execute(
                    select(Document.id, Document.filename).where(
                        Document.id.in_(doc_ids)
                    )
                )
                for doc_id, filename in doc_result:
                    doc_map[str(doc_id)] = filename
            else:
                doc_map = {}

        chunks = [
            ChunkResult(
                chunk_id=str(row.id),
                text=row.text,
                score=row.score,
                document_id=str(row.document_id),
                document_name=doc_map.get(str(row.document_id), "Unknown"),
            )
            for row in rows
        ]

        logger.info(
            f"vector retrieval is completed.\n query={query} \n num_results={len(chunks)}"
        )
        return chunks
