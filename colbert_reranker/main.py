"""ColBERT late-interaction reranking, served as a sidecar.

This runs in its own container because pylate pins sentence-transformers==5.3.0
while DocQ requires >=5.4.1 for its embedding model and cross-encoder. Installing
both in one environment would downgrade the library underneath the main
retrieval path.

Scoped to reranking rather than retrieval: MaxSim over an already-retrieved
candidate list needs no PLAID index and no changes to ingestion.
"""

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_NAME = os.getenv("COLBERT_MODEL", "lightonai/GTE-ModernColBERT-v1")
MAX_DOCUMENTS = int(os.getenv("COLBERT_MAX_DOCUMENTS", "200"))

app = FastAPI(title="colbert-reranker", version="1.0.0")


class RerankRequest(BaseModel):
    query: str = Field(min_length=1)
    documents: list[str]


class ScoredDocument(BaseModel):
    index: int
    score: float


class RerankResponse(BaseModel):
    model: str
    results: list[ScoredDocument]


@lru_cache(maxsize=1)
def get_model():
    """Load once, on first use, so container start is not blocked by it."""
    from pylate import models

    return models.ColBERT(model_name_or_path=MODEL_NAME)


def _score(query: str, documents: list[str]) -> list[tuple[int, float]]:
    from pylate import rank

    model = get_model()
    query_embedding = model.encode([query], is_query=True)
    document_embeddings = model.encode([documents], is_query=False)

    reranked = rank.rerank(
        documents_ids=[list(range(len(documents)))],
        queries_embeddings=query_embedding,
        documents_embeddings=document_embeddings,
    )
    return [(int(item["id"]), float(item["score"])) for item in reranked[0]]


@app.post("/rerank", response_model=RerankResponse)
async def rerank(request: RerankRequest):
    if not request.documents:
        return RerankResponse(model=MODEL_NAME, results=[])
    if len(request.documents) > MAX_DOCUMENTS:
        raise HTTPException(
            status_code=413,
            detail=f"too many documents: {len(request.documents)} > {MAX_DOCUMENTS}",
        )

    try:
        scored = _score(request.query, request.documents)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"rerank failed: {exc}") from exc

    return RerankResponse(
        model=MODEL_NAME,
        results=[ScoredDocument(index=i, score=s) for i, s in scored],
    )


@app.get("/health")
async def health():
    return {"status": "OK", "model": MODEL_NAME, "loaded": get_model.cache_info().currsize > 0}
