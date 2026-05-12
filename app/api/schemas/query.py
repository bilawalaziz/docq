from pydantic import BaseModel, Field
from typing import Optional
from uuid import UUID


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        description="Natural language question to ask against the document corpus.",
    )
    top_k: int = Field(
        5, ge=1, le=20, description="Number of most relevant chunks to retrieve."
    )
    document_ids: Optional[list[UUID]] = Field(
        None,
        description="Optional list of document UUIDs to restrict the search scope.",
    )


class SourceChunk(BaseModel):
    chunk_id: UUID
    score: float = Field(..., ge=0.0, le=1.0)
    document_name: str = Field(..., max_length=300)
    text_preview: str = Field(..., max_length=300)


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    processing_time_ms: float = Field(..., description="Time spent in milliseconds.")
