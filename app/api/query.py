from fastapi import APIRouter, HTTPException
from app.api.schemas.query import QueryRequest, QueryResponse
from app.services.qa import answer_question
from app.core.logging import get_logger

router = APIRouter(prefix="/query", tags=["Q&A"])

logger = get_logger(__name__)

@router.post("/", response_model=QueryResponse)
async def query_documents(req: QueryRequest):
    """
    Ask a question about the uploaded documents and it
    returns an answer with citations and retrieval sources.
    """
    try:
        doc_ids = None
        if req.document_ids:
            doc_ids = [str(doc_id) for doc_id in req.document_ids]

        result = await answer_question(
            query=req.question,
            top_k=req.top_k,
            document_ids=doc_ids
        )
        return QueryResponse(**result)

    except Exception as e:
        logger.exception("query failed")
        raise HTTPException(status_code=500, detail="Internal server error while processing the query.")