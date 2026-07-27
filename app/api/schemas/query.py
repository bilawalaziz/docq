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


class SearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        description="Search phrase to retrieve chunks for. No answer is generated.",
    )
    top_k: int = Field(
        5, ge=1, le=20, description="Number of most relevant chunks to retrieve."
    )
    document_ids: Optional[list[UUID]] = Field(
        None,
        description="Optional list of document UUIDs to restrict the search scope.",
    )


class RetrievedChunk(BaseModel):
    chunk_id: UUID
    score: float
    document_id: UUID
    document_name: str = Field("", max_length=300)
    text: str = Field(..., description="Full chunk text, not a preview.")


class SearchResponse(BaseModel):
    chunks: list[RetrievedChunk]
    processing_time_ms: float = Field(..., description="Time spent in milliseconds.")
    blocked: bool = Field(
        False, description="True when the input guard rejected the query."
    )
    violations: list[str] = Field(default_factory=list)
