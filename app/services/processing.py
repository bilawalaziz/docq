from pathlib import Path
from sqlalchemy import select
from app.celery_app import celery_app
from app.db.models import DocumentChunk, Document
from app.db.session import AsyncSessionLocal

import fitz


@celery_app.task(bind=True, max_retries=3)
def process_document_task(self, doc_id: str):

    async def _run():
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                select(Document).where(Document.id == doc_id)
            )

            doc = result.scalar_one_or_none()
            if not doc:
                return

            doc.status = "processing"
            await session.commit()

            try:
                filepath = Path(doc.file_path)
                if not filepath.exists():
                    raise FileNotFoundError(f"file {doc_id} does not exist!!")

                text = ""
                with fitz.open(str(filepath)) as pdf:
                    for page_num, page in enumerate(pdf, start=1):
                        text += page.get_text()

                chunk_size = 1000
                chunks = [
                    text[i : i + chunk_size] for i in range(0, len(text), chunk_size)
                ]

                for idx, chunk_text in enumerate(chunks):
                    chunk = DocumentChunk(
                        document_id=doc.id,
                        chunk_index=idx,
                        text=chunk_text,
                        page_number=None,  # todo: set it
                        embedding=None,  # todo : add llm to set it
                        extra_metadata={"source": doc.filename},
                    )
                    session.add(chunk)

                doc.status = "ready"
                await session.commit()

            except Exception as e:
                doc.status = "error"
                doc.error_message = str(e)
                await session.commit()
                raise self.retry(exc=e)

    import asyncio

    asyncio.run(_run())
