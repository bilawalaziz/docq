from fastapi import APIRouter, Depends, UploadFile, File, HTTPException
from sqlalchemy import select

from app.db.models import Document
from app.db.session import AsyncSessionLocal
from app.dependencies import require_auth
from app.services.document import upload_document, get_doc_status
from app.services.progress import read_progress

router = APIRouter(
    prefix="/documents", tags=["documents"], dependencies=[Depends(require_auth)]
)

PDF_MAGIC = b"%PDF"


@router.get("")
async def list_documents():
    """List uploaded documents so a client can scope a query to a subset."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(Document).order_by(Document.created_at.desc())
        )
        documents = result.scalars().all()

    return [
        {
            "id": str(doc.id),
            "filename": doc.filename,
            "status": doc.status,
            "created_at": doc.created_at.isoformat() if doc.created_at else None,
            "error_message": doc.error_message,
        }
        for doc in documents
    ]


@router.post("/upload", status_code=202)
async def upload(file: UploadFile = File(...)):
    content = await file.read()
    if not content[:4].startswith(PDF_MAGIC):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF")
    result = await upload_document(file.filename, content)
    return result


@router.get("/{document_id}/status")
async def get_status(document_id: str):
    doc = await get_doc_status(document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    in_flight = doc.status in ("uploaded", "processing")
    return {
        "id": str(doc.id),
        "status": doc.status,
        "error_message": doc.error_message,
        "progress": await read_progress(str(doc.id)) if in_flight else None,
    }
