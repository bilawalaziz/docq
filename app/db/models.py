import uuid
from sqlalchemy import String, Text, Integer, ForeignKey, Index
from sqlalchemy.orm import Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector
from app.db.base import BaseModel

class Document(BaseModel):
    __tablename__ = "documents"

    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    filepath: Mapped[str] = mapped_column(String(1024), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="uploaded")
    chunks = relationship("DocumentChunk", 
                        back_populates="Document", cascade="all, delete-orphan")

class DocumentChunk(BaseModel):
    __tablename__ = "document_chunks"

    doc_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("document.id"), nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=True)
    embedding = mapped_column(Vector(1536))
    metadata_: Mapped[dict] = mapped_column("jsonb", default={})

    document = relationship("Document", back_populates="chunks")

    __table_args__ = (
        Index("idx_chunk_document_id", "doc_id")
    )