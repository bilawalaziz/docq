from fastapi import APIRouter, Depends, HTTPException

from app.api.schemas.query import SearchRequest, SearchResponse
from app.core.logging import get_logger
from app.dependencies import get_qa_service, require_auth
from app.services.qa import QAService

router = APIRouter(
    prefix="/search", tags=["Q&A"], dependencies=[Depends(require_auth)]
)
logger = get_logger(__name__)


@router.post("", response_model=SearchResponse)
async def search_documents(
    req: SearchRequest, qa_service: QAService = Depends(get_qa_service)
):
    """Retrieve chunks without generating an answer.

    /query is for a client that wants prose. This is for a client that is
    itself a model and wants the evidence, so it can reason over the chunks
    rather than over a summary of them. The input guard runs either way.
    """
    try:
        doc_ids = (
            [str(doc_id) for doc_id in req.document_ids] if req.document_ids else None
        )
        result = await qa_service.search(
            query=req.query, top_k=req.top_k, document_ids=doc_ids
        )
        return SearchResponse(**result)
    except Exception:
        logger.exception("search failed")
        raise HTTPException(
            status_code=500, detail="Internal server error while searching."
        )
