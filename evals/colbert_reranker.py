"""Client for the ColBERT reranking sidecar.

The model runs in a separate container because its library pins a
sentence-transformers version incompatible with the one this application needs.
"""

import httpx

from app.config import settings
from app.core.logging import get_logger
from app.services.retrieval.base import ChunkResult

logger = get_logger(__name__)


class ColbertRerankerError(RuntimeError):
    pass


class ColbertReranker:
    name = "colbert"

    def __init__(self, url: str | None = None, timeout: float | None = None):
        self.url = (url or settings.colbert_url).rstrip("/")
        self.timeout = timeout or settings.colbert_timeout

    def rerank(self, query: str, chunks: list[ChunkResult]) -> list[ChunkResult]:
        if not chunks:
            return chunks

        try:
            response = httpx.post(
                f"{self.url}/rerank",
                json={"query": query, "documents": [c.text for c in chunks]},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            raise ColbertRerankerError(
                f"colbert sidecar at {self.url} is unreachable: {exc}. "
                "Start it with: docker compose up -d colbert-reranker"
            ) from exc

        results = payload.get("results", [])
        if not results:
            return chunks

        # MaxSim scores are unbounded, but ChunkResult requires 0..1, so they are
        # min-max normalized the same way the cross-encoder path does. That
        # destroys the absolute signal, so `relevance` is deliberately left as
        # whatever retrieval set it to: a cosine that means something is better
        # than a ColBERT score that has been normalised into meaninglessness.
        scores = [r["score"] for r in results]
        low, high = min(scores), max(scores)
        span = high - low

        ranked: list[ChunkResult] = []
        for result in results:
            chunk = chunks[result["index"]]
            chunk.score = (result["score"] - low) / span if span else 0.5
            ranked.append(chunk)

        logger.info("colbert rerank complete", n_chunks=len(chunks))
        return ranked
