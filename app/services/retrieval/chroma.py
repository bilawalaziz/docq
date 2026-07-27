import asyncio
from typing import List

from langfuse import observe
from sqlalchemy import select

from app.config import settings
from app.core.logging import get_logger
from app.db.models import Document
from app.db.session import AsyncSessionLocal
from app.services.embeddings import embed_texts
from app.services.retrieval.base import ChunkResult, get_reranker

logger = get_logger(__name__)


class ChromaRetriever:
    """Retrieves chunks from a Chroma collection, with optional cross-encoder reranking.

    Chroma holds the vectors; Postgres remains the source of truth for document
    metadata, so filenames are resolved from there as in the other retrievers.
    """

    def __init__(self, collection=None):
        self._collection = collection

    @property
    def collection(self):
        if self._collection is None:
            from app.services.chroma_client import get_collection

            self._collection = get_collection()
        return self._collection

    @observe
    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_doc_ids: list[str] = None,
    ) -> List[ChunkResult]:
        reranker = get_reranker()
        if reranker:
            multiplier = settings.reranker_candidate_multiplier
            fetch_k = max(top_k * multiplier, top_k + 1)
        else:
            fetch_k = top_k

        query_embedding = await asyncio.to_thread(embed_texts, [query])

        where = {"document_id": {"$in": filter_doc_ids}} if filter_doc_ids else None
        result = await asyncio.wait_for(
            asyncio.to_thread(
                self.collection.query,
                query_embeddings=query_embedding,
                n_results=fetch_k,
                where=where,
            ),
            timeout=settings.chroma_timeout,
        )

        ids = result.get("ids", [[]])[0]
        if not ids:
            return []

        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        chunks = [
            ChunkResult(
                chunk_id=chunk_id,
                text=text,
                # cosine distance -> similarity, clamped to the 0..1 score contract
                score=max(0.0, min(1.0, 1.0 - distance)),
                document_id=str(metadata.get("document_id", "")),
                relevance=max(0.0, min(1.0, 1.0 - distance)),
            )
            for chunk_id, text, metadata, distance in zip(
                ids, documents, metadatas, distances
            )
        ]

        if reranker:
            chunks = await asyncio.to_thread(reranker.rerank, query, chunks)
            chunks = chunks[:top_k]

        await self._attach_document_names(chunks)

        logger.info(
            f"Chroma retrieval completed. query='{query}' num_results={len(chunks)} "
            f"reranker={'on' if reranker else 'off'}"
        )
        return chunks

    async def _attach_document_names(self, chunks: List[ChunkResult]) -> None:
        doc_ids = {c.document_id for c in chunks if c.document_id}
        if not doc_ids:
            return
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(Document.id, Document.filename).where(Document.id.in_(doc_ids))
            )
            doc_map = {str(doc_id): filename for doc_id, filename in result}
        for chunk in chunks:
            chunk.document_name = doc_map.get(chunk.document_id, "Unknown")
