import logging
from typing import List
from sentence_transformers import CrossEncoder
from app.services.retrieval.base import ChunkResult

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        logger.info(f"Loading cross-encoder model: {model_name}")
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, chunks: List[ChunkResult]) -> List[ChunkResult]:
        """Rerank chunks by their relevance to the query using a cross-encoder."""
        if not chunks:
            return chunks

        # Build query-chunk pairs
        pairs = [[query, chunk.text] for chunk in chunks]
        scores = self.model.predict(pairs)

        min_score = min(scores)
        max_score = max(scores)
        if max_score - min_score > 0:
            norm_scores = [(s - min_score) / (max_score - min_score) for s in scores]
        else:
            norm_scores = [0.5] * len(scores)  # all equal, map to midpoint

        for chunk, score in zip(chunks, norm_scores):
            chunk.score = float(score)

        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks
