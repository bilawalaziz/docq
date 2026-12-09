from pathlib import Path
from sqlalchemy import select
from app.celery_app import celery_app
from app.db.models import Document, DocumentChunk
from app.db.sync_session import SyncSessionLocal
from app.services.embeddings import embed_texts
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from app.core.logging import get_logger
from app.config import settings
from app.services.corpus import bump_version
from app.services.progress import ProgressReporter
from langfuse import get_client, observe

logger = get_logger(__name__)

EMBED_BATCH_SIZE = 64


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
@observe(name="ingest-document", as_type="chain", capture_input=False)
def process_document_task(self, doc_id: str):
    """Parse, chunk, embed and store one PDF."""
    get_client().update_current_span(input={"document_id": doc_id})
    session = SyncSessionLocal()
    progress = ProgressReporter(doc_id)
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

        page_count = len(PdfReader(str(filepath)).pages)
        progress.update("reading", 0, page_count)
        pages = []
        for page in PyPDFLoader(str(filepath)).lazy_load():
            pages.append(page)
            progress.update("reading", len(pages), page_count)
        full_text = "\n".join(p.page_content for p in pages)

        if not full_text.strip():
            raise ValueError("No text extracted from document")

        progress.update("chunking", 0, 1)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = text_splitter.split_text(full_text)

        embeddings = []
        progress.update("embedding", 0, len(chunks))
        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            embeddings += embed_texts(chunks[start : start + EMBED_BATCH_SIZE])
            progress.update("embedding", len(embeddings), len(chunks))

        progress.update("saving", 0, 1)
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
        bump_version()
        stage_seconds = progress.finish()

        if settings.chroma_enabled:
            _index_in_chroma(doc, chunk_rows, embeddings)
        logger.info(
            "document processed successfully",
            document_id=doc_id,
            pages=len(pages),
            chunks=len(chunks),
            stage_seconds=stage_seconds,
        )

    except Exception as e:
        progress.finish()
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
