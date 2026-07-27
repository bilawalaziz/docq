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


class RetrievalStats(BaseModel):
    chunks: int = 0
    documents: int = 0
    retriever: str = ""
    reranker: str = "none"
    # None rather than 0.0 when nothing was retrieved: no score is not a score
    # of zero, and a dashboard that renders the two the same is misleading.
    top_score: Optional[float] = None
    mean_score: Optional[float] = None
    min_score: Optional[float] = None
    score_spread: Optional[float] = Field(
        None,
        description="Top minus bottom relevance. A wide spread means most of "
        "the context contributed little.",
    )


class TokenStats(BaseModel):
    input: int = 0
    output: int = 0
    total: int = 0


class CostStats(BaseModel):
    usd: Optional[float] = None
    basis: str = Field(
        "unknown",
        description="local (self-hosted, no per-token price), priced "
        "(configured rate), unknown (hosted model with no rate configured), "
        "langfuse (billed figure read back from the trace).",
    )


class ModelStats(BaseModel):
    provider: str = ""
    name: str = ""


class GuardStats(BaseModel):
    input: list[str] = Field(default_factory=list)
    context: list[str] = Field(
        default_factory=list,
        description="Instruction-like text neutralised in retrieved documents.",
    )
    output: list[str] = Field(default_factory=list)


class QueryStats(BaseModel):
    timings_ms: dict[str, float] = Field(default_factory=dict)
    retrieval: RetrievalStats = Field(default_factory=RetrievalStats)
    tokens: TokenStats = Field(default_factory=TokenStats)
    cost: CostStats = Field(default_factory=CostStats)
    model: ModelStats = Field(default_factory=ModelStats)
    guards: GuardStats = Field(default_factory=GuardStats)


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    processing_time_ms: float = Field(..., description="Time spent in milliseconds.")
    trace_id: Optional[str] = Field(
        None, description="Langfuse trace id, for looking up billed cost."
    )
    stats: Optional[QueryStats] = None


class TraceCostResponse(BaseModel):
    usd: Optional[float] = None
    basis: str = "unavailable"
    observations: int = 0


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
