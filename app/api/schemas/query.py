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
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Rank position within this response, min-max normalised. "
        "Not comparable between queries.",
    )
    relevance: Optional[float] = Field(
        None,
        description="Absolute relevance, comparable across queries. None when "
        "the retriever could not supply one.",
    )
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


class CloudEquivalent(BaseModel):
    usd: float
    input_usd: float
    output_usd: float
    priced_as: str


class CostStats(BaseModel):
    usd: Optional[float] = None
    basis: str = Field(
        "unknown",
        description="local (self-hosted, no per-token price), priced "
        "(configured rate), unknown (hosted model with no rate configured), "
        "langfuse (billed figure read back from the trace).",
    )
    cloud_equivalent: Optional[CloudEquivalent] = Field(
        None,
        description="For a self-hosted model with a hosted twin: what that "
        "hosted model would have charged. An estimate, not a bill.",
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


class ConfidenceStats(BaseModel):
    enabled: bool = False
    considered: int = 0
    kept: int = 0
    dropped: int = 0
    dropped_below_floor: int = Field(
        0, description="Below the absolute relevance floor."
    )
    dropped_below_relative: int = Field(
        0, description="Too far below the best chunk in this result set."
    )
    unscored: int = Field(
        0,
        description="Chunks with no absolute relevance available. Always kept: "
        "unknown is not the same as irrelevant.",
    )
    top_relevance: Optional[float] = Field(
        None,
        description="Best absolute relevance among the candidates. Unlike "
        "score, this is comparable across queries.",
    )
    abstained: bool = Field(
        False,
        description="True when nothing cleared the floor and no generation was "
        "attempted.",
    )


class CacheStats(BaseModel):
    status: str = Field(
        "disabled",
        description="hit, miss, bypass (cache could not be used safely, so the "
        "request ran uncached), or disabled for this request.",
    )
    entry_id: Optional[str] = Field(
        None, description="Cache entry reused on a hit; DELETE /query/cache/{id}."
    )
    similarity: Optional[float] = Field(
        None,
        description="Similarity to the nearest cached question, on a hit or a miss.",
    )
    age_seconds: Optional[float] = None
    matched_question: Optional[str] = Field(
        None,
        description="The question whose answer was reused. Shown so a wrong "
        "match is visible rather than silent.",
    )
    tokens_avoided: int = 0
    usd_avoided: Optional[float] = None
    cost_basis: Optional[str] = None


class QueryStats(BaseModel):
    timings_ms: dict[str, float] = Field(default_factory=dict)
    # On a cache hit nothing is retrieved, so these are the zero values even
    # though the response carries the original answer's sources.
    retrieval: RetrievalStats = Field(default_factory=RetrievalStats)
    tokens: TokenStats = Field(default_factory=TokenStats)
    cost: CostStats = Field(default_factory=CostStats)
    model: ModelStats = Field(default_factory=ModelStats)
    guards: GuardStats = Field(default_factory=GuardStats)
    cache: CacheStats = Field(default_factory=CacheStats)
    confidence: Optional[ConfidenceStats] = Field(
        None, description="Absent when the request never reached retrieval."
    )


class CacheSummary(BaseModel):
    hits: int = 0
    misses: int = 0
    lookups: int = 0
    hit_rate: Optional[float] = Field(
        None, description="None rather than 0.0 before any lookup has happened."
    )
    tokens_avoided: int = 0
    usd_avoided: float = 0.0
    priced_hits: int = Field(
        0, description="Hits whose original generation had a known price."
    )
    unpriced_hits: int = Field(
        0,
        description="Hits that saved tokens and latency but no money — a "
        "self-hosted model, or a hosted one with no rate configured.",
    )
    threshold: float = 0.95
    ttl_seconds: float = 3600.0
    enabled: bool = True


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    processing_time_ms: float = Field(..., description="Time spent in milliseconds.")
    trace_id: Optional[str] = Field(
        None, description="Langfuse trace id, for looking up billed cost."
    )
    stats: Optional[QueryStats] = None


class EstimateRange(BaseModel):
    low: float
    expected: float
    high: float


class EstimateTokens(BaseModel):
    input: int
    output: EstimateRange


class EstimateCost(BaseModel):
    basis: str = Field(..., description="local, priced, unknown, or none when nothing is generated.")
    usd: Optional[EstimateRange] = None
    cloud_equivalent_usd: Optional[EstimateRange] = None
    priced_as: Optional[str] = None


class QueryEstimate(BaseModel):
    path: str = Field(..., description="generate, cache_hit, abstain, no_results or blocked.")
    measured_ms: float = Field(..., description="Time the pre-generation stages took just now.")
    seconds: Optional[EstimateRange] = Field(
        None, description="Absent until this model has answered at least once."
    )
    tokens: Optional[EstimateTokens] = None
    cost: EstimateCost
    history_samples: int = Field(..., description="Past generations the estimate is based on.")


class FeedbackRequest(BaseModel):
    trace_id: str = Field(..., pattern=r"^[0-9a-f]{32}$")
    helpful: bool
    comment: Optional[str] = Field(None, max_length=500)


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
    relevance: Optional[float] = None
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
