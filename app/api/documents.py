from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.document import upload_document, get_doc_status
from app.db.session import AsyncSessionLocal
from app.db.models import Document

router = APIRouter(prefix="/documents", tags=["documents"])

@router.post("/upload", status_code=202)
async def upload(file: UploadFile=File(...)):
    content = await file.read()
    result = await upload_document(file.filename, content)
    return result

@router.get("/{document_id}/status")
async def get_status(document_id: str):
    doc = await get_doc_status(document_id)
    if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
    return {
        "id": str(doc.id),
        "status": doc.status,
        "error_message": doc.error_message
    }