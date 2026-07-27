"""Cohere Rerank adapter.

Unlike the local cross-encoders this sends query and chunk text to a hosted
API, so it needs a key, costs money per call, and takes document text off the
machine. That last point runs against this project's local-first premise, which
is why network-backed rerankers are opt-in rather than part of a default run.
"""

import os

from app.core.logging import get_logger
from app.services.retrieval.base import ChunkResult

logger = get_logger(__name__)

DEFAULT_MODEL = "rerank-v3.5"
REQUEST_TIMEOUT = 30.0


class CohereRerankerError(RuntimeError):
    pass


class CohereReranker:
    name = "cohere"

    def __init__(self, model: str = DEFAULT_MODEL, client=None, api_key: str | None = None):
        self.model = model
        self._client = client
        self._api_key = api_key or os.getenv("COHERE_API_KEY", "")

    @property
    def client(self):
        if self._client is None:
            if not self._api_key:
                raise CohereRerankerError(
                    "COHERE_API_KEY is not set; the cohere reranker cannot run."
                )
            try:
                import cohere
            except ImportError as exc:
                raise CohereRerankerError(
                    "cohere is not installed. Install the eval extra: "
                    "uv sync --extra eval"
                ) from exc
            self._client = cohere.ClientV2(
                api_key=self._api_key, timeout=REQUEST_TIMEOUT
            )
        return self._client

    def rerank(self, query: str, chunks: list[ChunkResult]) -> list[ChunkResult]:
        if not chunks:
            return chunks

        response = self.client.rerank(
            model=self.model,
            query=query,
            documents=[c.text for c in chunks],
            top_n=len(chunks),
        )

        ranked: list[ChunkResult] = []
        for result in response.results:
            chunk = chunks[result.index]
            # Cohere returns a 0..1 relevance score, matching the ChunkResult
            # contract, so no renormalisation is needed. It is also absolute
            # rather than normalised over this candidate set, which makes it a
            # valid confidence signal as well as a ranking one.
            chunk.score = float(result.relevance_score)
            chunk.relevance = float(result.relevance_score)
            ranked.append(chunk)

        logger.info("cohere rerank complete", model=self.model, n_chunks=len(chunks))
        return ranked
