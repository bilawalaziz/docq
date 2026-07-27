import logging
import math
from typing import List
from sentence_transformers import CrossEncoder
from app.services.retrieval.base import ChunkResult

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    # Written out rather than 1/(1+exp(-x)) because ms-marco returns logits
    # around -11 for irrelevant pairs, and exp(11) is fine but exp(750) is not.
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        logger.info(f"Loading cross-encoder model: {model_name}")
        self.model = CrossEncoder(model_name)
        # ms-marco ships with Identity(), so predict() returns logits and the
        # calibration below is needed. A model configured with Sigmoid() has
        # already done it, and applying it twice would squash every score
        # towards 0.5.
        activation = getattr(self.model, "activation_fn", None)
        self.returns_probabilities = type(activation).__name__.lower() == "sigmoid"

    def rerank(self, query: str, chunks: List[ChunkResult]) -> List[ChunkResult]:
        """Rerank chunks by their relevance to the query using a cross-encoder.

        Sets two things per chunk. ``relevance`` is the calibrated probability,
        which survives comparison across queries. ``score`` stays min-max
        normalised over this candidate set, because callers and the API schema
        treat it as a 0-1 ranking position.

        The distinction is not cosmetic: for a query the corpus cannot answer,
        every raw logit lands near -11, and the normalisation still promotes the
        best of them to score 1.0. Read alone, ``score`` reports total
        confidence in a chunk the model considers irrelevant.
        """
        if not chunks:
            return chunks

        # Build query-chunk pairs
        pairs = [[query, chunk.text] for chunk in chunks]
        scores = [float(s) for s in self.model.predict(pairs)]

        for chunk, raw in zip(chunks, scores):
            chunk.relevance = raw if self.returns_probabilities else _sigmoid(raw)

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
