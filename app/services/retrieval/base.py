from typing import Protocol, List
from pydantic import BaseModel
from app.config import settings


class ChunkResult(BaseModel):
    """A retrieved chunk carrying two different notions of "good".

    ``score`` ranks chunks *within one response*. Every retriever here
    min-max normalises it over the candidates it happened to fetch, so the best
    chunk scores 1.0 whether it is an exact answer or the least bad of five
    irrelevant passages. It orders results; it cannot judge them.

    ``relevance`` is absolute and comparable across queries: the cross-encoder's
    calibrated probability when a reranker ran, otherwise the raw cosine
    similarity. This is the only signal a confidence cutoff can be built on.
    It is None when no absolute signal was available, which means *unknown* and
    must never be read as zero.
    """

    chunk_id: str
    text: str
    score: float
    document_id: str
    document_name: str = ""
    relevance: float | None = None


class RetrieverProtocol(Protocol):
    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_doc_ids: list[str] | None = None,
    ) -> List[ChunkResult]: ...


# lazy‑loaded cross‑encoder reranker
_reranker = None


def get_reranker():
    """Return the reranker instance if RERANKER_MODEL is set, else None."""
    global _reranker
    if _reranker is None and settings.reranker_model:
        from app.services.reranker import Reranker

        _reranker = Reranker(settings.reranker_model)
    return _reranker
