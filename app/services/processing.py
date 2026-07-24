from pathlib import Path
from sqlalchemy import select
from app.celery_app import celery_app
from app.db.models import Document, DocumentChunk
from app.db.sync_session import SyncSessionLocal
from app.services.embeddings import embed_texts
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.logging import get_logger
from app.config import settings
from langfuse import observe

logger = get_logger(__name__)


def _index_in_chroma(doc, chunk_rows, embeddings) -> None:
    """Mirror chunks into Chroma. Postgres stays canonical, so failures here
    must not fail an otherwise successful ingestion."""
    from app.services.chroma_client import get_collection

    try:
        get_collection().upsert(
            ids=[str(c.id) for c in chunk_rows],
            embeddings=embeddings,
            documents=[c.text for c in chunk_rows],
            metadatas=[
                {
                    "document_id": str(doc.id),
                    "chunk_index": c.chunk_index,
                    "source": doc.filename,
                }
                for c in chunk_rows
            ],
        )
        logger.info(
            "chunks indexed in chroma", document_id=str(doc.id), chunks=len(chunk_rows)
        )
    except Exception:
        logger.exception("chroma indexing failed", document_id=str(doc.id))


@celery_app.task(bind=True, max_retries=3)
@observe(name="celery-call", as_type="tool")
def process_document_task(self, doc_id: str):
    """
    Parse PDF, chunk, embed, store
    runs in a Celery worker with synchronous database access
    """
    session = SyncSessionLocal()
    try:
        doc = session.execute(
            select(Document).where(Document.id == doc_id)
        ).scalar_one_or_none()

        if not doc:
            logger.warning("document not found, skipping", document_id=doc_id)
            return

        doc.status = "processing"
        session.commit()

        filepath = Path(doc.file_path)
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        # Load PDF
        loader = PyPDFLoader(str(filepath))
        pages = loader.load()
        full_text = "\n".join(p.page_content for p in pages)

        if not full_text.strip():
            raise ValueError("No text extracted from document")

        # Chunk pdf text
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = text_splitter.split_text(full_text)

        # generate embeddings
        embeddings = embed_texts(chunks)

        # save chunks with embeddings
        chunk_rows = []
        for idx, (text, embedding) in enumerate(zip(chunks, embeddings)):
            chunk = DocumentChunk(
                document_id=doc.id,
                chunk_index=idx,
                text=text,
                page_number=None,
                embedding=embedding,
                extra_metadata={"source": doc.filename},
            )
            session.add(chunk)
            chunk_rows.append(chunk)

        doc.status = "ready"
        session.commit()

        if settings.chroma_enabled:
            _index_in_chroma(doc, chunk_rows, embeddings)
        logger.info(
            "document processed successfully", document_id=doc_id, chunks=len(chunks)
        )

    except Exception as e:
        session.rollback()
        doc = session.get(Document, doc_id)
        if doc:
            doc.status = "error"
            doc.error_message = str(e)[:500]
            session.commit()
        logger.exception("document processing failed", document_id=doc_id)
        raise self.retry(exc=e)

    finally:
        session.close()
