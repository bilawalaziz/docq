import chromadb

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

COLLECTION_NAME = "document_chunks"

_collection = None


def get_collection():
    """Return the shared Chroma collection, connecting on first use."""
    global _collection
    if _collection is None:
        client = chromadb.HttpClient(
            host=settings.chroma_host, port=settings.chroma_port
        )
        _collection = client.get_or_create_collection(
            name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
        )
        logger.info(
            "chroma collection ready",
            host=settings.chroma_host,
            collection=COLLECTION_NAME,
        )
    return _collection
