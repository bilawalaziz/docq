from typing import Protocol, List
from pydantic import BaseModel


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
