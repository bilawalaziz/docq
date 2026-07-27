"""Query transformation strategies.

Both trade an extra LLM call per query for better recall on questions phrased
differently from the source text. They are composed as retriever decorators, so
they can be measured by the same evaluation harness as everything else.
"""

import asyncio

from app.core.logging import get_logger
from app.services.retrieval.base import ChunkResult

logger = get_logger(__name__)

HYDE_PROMPT = """Write a short factual passage that would answer this question.
Do not say you are unsure and do not mention the question. Write only the passage.

Question: {query}"""

MULTI_QUERY_PROMPT = """Rewrite the question below {n} different ways, each using
different words but keeping the same meaning. Vary the vocabulary so that a
keyword search would match different documents.

Return one rewrite per line, with no numbering or extra text.

Question: {query}"""

RRF_K = 60


def reciprocal_rank_fusion(
    rankings: list[list[ChunkResult]], k: int = RRF_K
) -> list[ChunkResult]:
    """Merge several rankings by summed reciprocal rank.

    Rank position is used rather than score because scores from separate
    retrieval passes are not on a comparable scale.
    """
    scores: dict[str, float] = {}
    chunks: dict[str, ChunkResult] = {}

    for ranking in rankings:
        for position, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + position)
            chunks.setdefault(chunk.chunk_id, chunk)

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ordered:
        return []

    # Normalize into the 0..1 range ChunkResult documents.
    top = ordered[0][1]
    fused = []
    for chunk_id, score in ordered:
        chunk = chunks[chunk_id].model_copy()
        chunk.score = score / top if top else 0.0
        fused.append(chunk)
    return fused


def parse_rewrites(raw: str, limit: int) -> list[str]:
    """Pull rewritten questions out of the model's response."""
    rewrites = []
    for line in (raw or "").splitlines():
        cleaned = line.strip().lstrip("0123456789.-) ").strip()
        # Models often prefix a sentence of commentary; require question-like text.
        if len(cleaned.split()) >= 3 and cleaned not in rewrites:
            rewrites.append(cleaned)
    return rewrites[:limit]


class HydeRetriever:
    """Searches with a hypothetical answer instead of the question itself.

    A question and the passage answering it often share few words. Generating a
    plausible answer first produces text that sits closer to the target passage
    in embedding space.
    """

    def __init__(self, inner, llm, include_query: bool = True):
        self.inner = inner
        self.llm = llm
        # Keeping the original question preserves the lexical half of hybrid
        # search, which a hallucinated passage would otherwise pull away from.
        self.include_query = include_query

    async def retrieve(
        self, query: str, top_k: int = 5, filter_doc_ids: list[str] | None = None
    ) -> list[ChunkResult]:
        try:
            hypothetical, _usage, _metadata = await self.llm.generate(
                HYDE_PROMPT.format(query=query)
            )
        except Exception as exc:
            logger.warning("hyde generation failed, using the raw query", error=str(exc))
            return await self.inner.retrieve(
                query, top_k=top_k, filter_doc_ids=filter_doc_ids
            )

        search_text = (
            f"{query}\n\n{hypothetical.strip()}"
            if self.include_query
            else hypothetical.strip()
        )
        return await self.inner.retrieve(
            search_text, top_k=top_k, filter_doc_ids=filter_doc_ids
        )


class MultiQueryRetriever:
    """Retrieves for several paraphrases and fuses the rankings."""

    def __init__(self, inner, llm, n_queries: int = 3):
        self.inner = inner
        self.llm = llm
        self.n_queries = n_queries

    async def retrieve(
        self, query: str, top_k: int = 5, filter_doc_ids: list[str] | None = None
    ) -> list[ChunkResult]:
        try:
            raw, _usage, _metadata = await self.llm.generate(
                MULTI_QUERY_PROMPT.format(query=query, n=self.n_queries)
            )
            rewrites = parse_rewrites(raw, self.n_queries)
        except Exception as exc:
            logger.warning("query expansion failed, using the raw query", error=str(exc))
            rewrites = []

        queries = [query, *rewrites]
        rankings = await asyncio.gather(
            *(
                self.inner.retrieve(q, top_k=top_k, filter_doc_ids=filter_doc_ids)
                for q in queries
            )
        )

        fused = reciprocal_rank_fusion(list(rankings))
        logger.info("multi-query retrieval complete", variants=len(queries))
        return fused[:top_k]
