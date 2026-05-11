import hashlib
import uuid
from pathlib import Path
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.models import Document
from app.db.session import AsyncSessionLocal
from app.services.processing import process_document_task

UPLOAD_DIR=Path("/tmp/docq_uploads")

async def upload_document(filename: str, file_content: bytes) -> dict:
    content_hash = hashlib.sha256(file_content).hexdigest()

    async with  AsyncSessionLocal() as session:
        result = await session.execute(
            select(Document).where(Document.content_hash==content_hash)
        )

        existing_doc = result.scalar_one_or_none()
        
        if existing_doc:
            return {
                "id": str(existing_doc.id),
                "status": existing_doc.status,
                "duplicate": True
            }
        
        document = Document(
            filename=filename,
            content_hash=content_hash,
            file_path=None,
            status="uploaded"
        )
        
        session.add(document)
        await session.commit()
        await session.refresh(document)

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        filepath = UPLOAD_DIR/f"{document.id}.pdf"
        filepath.write_bytes(file_content)
        document.file_path=str(filepath)
        await session.commit()

        process_document_task.delay(str(document.id))

        return {
                "id": str(document.id),
                "status": document.status,
                "duplicate": False
            }
    

async def get_doc_status(document_id: str):
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(Document).where(Document.id == document_id)
        )
        doc = result.scalar_one_or_none()

    return doc