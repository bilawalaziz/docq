from typing import Protocol, List
from pydantic import BaseModel
from app.config import settings


class ChunkResult(BaseModel):
    chunk_id: str
    text: str
    score: float
    document_id: str
    document_name: str = ""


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
    if _reranker is None and settings.RERANKER_MODEL:
        from app.services.reranker import Reranker

        _reranker = Reranker(settings.RERANKER_MODEL)
    return _reranker
