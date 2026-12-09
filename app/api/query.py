import asyncio
import time
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse
from app.api.schemas.query import (
    CacheSummary,
    FeedbackRequest,
    QueryEstimate,
    QueryRequest,
    QueryResponse,
    TraceCostResponse,
)
from app.services.llm.base import LLMUnavailable
from app.services.qa import QAService
from app.core.logging import get_logger
from app.core.observability import mask_pii, query_scores, tracing_enabled
from app.services.qa.topics import get_topic_classifier
from app.dependencies import get_qa_service, get_semantic_cache, require_auth
from langfuse import get_client, propagate_attributes


router = APIRouter(
    prefix="/query", tags=["Q&A"], dependencies=[Depends(require_auth)]
)
logger = get_logger(__name__)


# Optional: catch accidental trailing slash and redirect to /query
@router.post("/", include_in_schema=False)
async def redirect_trailing_slash(req: QueryRequest, request: Request):
    """Redirect POST /query/ to /query (avoid 307)."""
    return RedirectResponse(url="/query", status_code=308)


@router.get("/cost/{trace_id}", response_model=TraceCostResponse)
async def trace_cost(trace_id: str):
    """Billed cost of a previous answer, once Langfuse has costed the trace.

    Separate from the answer because Langfuse computes cost server-side after
    ingestion; blocking the answer on that round trip would add latency for a
    figure that is usually still null on the first ask.
    """
    from app.services.llm.langfuse_cost import fetch_trace_cost

    return TraceCostResponse(**fetch_trace_cost(trace_id))


@router.post("/feedback", response_model=dict)
async def query_feedback(req: FeedbackRequest, background: BackgroundTasks):
    """Thumbs up or down on an answer, recorded as a score on its trace."""
    langfuse = get_client()
    langfuse.create_score(
        trace_id=req.trace_id,
        # One per trace, so changing your mind replaces the earlier rating.
        score_id=f"user_feedback-{req.trace_id}",
        name="user_feedback",
        value=1 if req.helpful else 0,
        data_type="BOOLEAN",
        comment=mask_pii(data=req.comment) if req.comment else None,
    )
    background.add_task(langfuse.flush)
    return {"recorded": tracing_enabled()}


async def _classify_topic(question: str) -> tuple[str, float] | None:
    classifier = get_topic_classifier()
    if classifier is None:
        return None
    try:
        return await asyncio.to_thread(classifier.classify, question)
    except Exception:
        logger.warning("topic classification failed", exc_info=True)
        return None


@router.get("/cache", response_model=CacheSummary)
async def cache_summary():
    """Cumulative effect of the semantic cache since the counters were reset.

    The dollar figure covers only hits whose original generation had a known
    price. A hit on a self-hosted model still saves the tokens and the latency,
    and reporting those as a saving of $0 would understate it as badly as
    pricing them would overstate it — so both counts are returned.
    """
    cache = get_semantic_cache()
    if cache is None:
        return CacheSummary(enabled=False)
    return CacheSummary(enabled=True, **await cache.summary())


@router.delete("/cache", response_model=dict)
async def cache_clear():
    """Drop every cached answer. Counters are kept, so the hit rate stays
    comparable across a corpus reload."""
    cache = get_semantic_cache()
    if cache is None:
        return {"enabled": False, "removed": 0}
    return {"enabled": True, "removed": await cache.clear()}


@router.delete("/cache/{entry_id}", response_model=dict)
async def cache_invalidate(entry_id: str):
    """Drop one cached answer; a hit's stats carry its id."""
    cache = get_semantic_cache()
    if cache is None:
        return {"enabled": False, "removed": False}
    try:
        removed = await cache.invalidate(entry_id)
    except Exception:
        logger.warning("semantic cache invalidation failed", exc_info=True)
        raise HTTPException(status_code=503, detail="The cache is unavailable.")
    if not removed:
        raise HTTPException(status_code=404, detail="No cached answer with that id.")
    return {"enabled": True, "removed": True}


@router.post("/estimate", response_model=QueryEstimate)
async def estimate_query(
    req: QueryRequest,
    request: Request,
    background: BackgroundTasks,
    qa_service: QAService = Depends(get_qa_service),
    claims: dict | None = Depends(require_auth),
):
    """Expected time and cost of answering, without calling the model."""
    langfuse = get_client()
    doc_ids = [str(doc_id) for doc_id in req.document_ids] if req.document_ids else None
    background.add_task(langfuse.flush)
    with langfuse.start_as_current_observation(
        name="estimate-query",
        input={"question": req.question, "top_k": req.top_k, "document_ids": doc_ids},
    ) as span:
        with propagate_attributes(
            user_id=claims["sub"] if claims else request.headers.get("X-User-Id"),
            session_id=request.headers.get("X-Session-Id"),
            tags=["estimate"],
        ):
            result = await qa_service.estimate(
                query=req.question, top_k=req.top_k, document_ids=doc_ids
            )
            span.update(output={k: result[k] for k in ("path", "seconds", "cost")})
            return QueryEstimate(**result)


@router.post("", response_model=QueryResponse)
async def query_documents(
    req: QueryRequest,
    request: Request,
    background: BackgroundTasks,
    qa_service: QAService = Depends(get_qa_service),
    claims: dict | None = Depends(require_auth),
):
    """Answer a question from the uploaded documents, traced in Langfuse."""

    langfuse = get_client()
    # The verified subject, not a client-supplied header, when auth is on.
    user_id = claims["sub"] if claims else request.headers.get("X-User-Id")
    doc_ids = [str(doc_id) for doc_id in req.document_ids] if req.document_ids else None
    # After the response is sent, so the cost lookup finds the trace sooner.
    background.add_task(langfuse.flush)

    with langfuse.start_as_current_observation(
        name="answer-query",
        input={"question": req.question, "top_k": req.top_k, "document_ids": doc_ids},
    ) as span:
        with propagate_attributes(
            user_id=user_id,
            session_id=request.headers.get("X-Session-Id"),
            tags=["query"],
        ):
            try:
                start = time.time()
                result = await qa_service.answer_question(
                    query=req.question, top_k=req.top_k, document_ids=doc_ids
                )
                result["processing_time_ms"] = (time.time() - start) * 1000
                # Returned so the caller can ask Langfuse for the billed cost.
                result["trace_id"] = span.trace_id
                topic = await _classify_topic(req.question)
                for name, value, data_type in query_scores(result):
                    span.score_trace(name=name, value=value, data_type=data_type)
                if topic:
                    span.score_trace(
                        name="topic", value=topic[0], data_type="CATEGORICAL"
                    )
                span.update(
                    output=result["answer"],
                    metadata={
                        "topic": topic[0] if topic else None,
                        "topic_similarity": round(topic[1], 3) if topic else None,
                        "blocked": bool(result.get("blocked")),
                        "sources": [
                            {"document": s["document_name"], "chunk_id": s["chunk_id"]}
                            for s in result["sources"]
                        ],
                        "stats": result.get("stats"),
                    },
                )
                return QueryResponse(**result)

            except LLMUnavailable as e:
                span.update(level="ERROR", status_message=str(e))
                raise HTTPException(
                    status_code=503,
                    detail=f"{e} Try again later.",
                )
            except Exception as e:
                logger.exception("query failed")
                span.update(level="ERROR", status_message=type(e).__name__)
                raise HTTPException(
                    status_code=500,
                    detail="Internal server error while processing the query.",
                )
