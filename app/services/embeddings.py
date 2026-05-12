from sentence_transformers import SentenceTransformer
from app.core.logging import get_logger

logger = get_logger(__name__)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
logger.info("local embedding model loaded", model="all-MiniLM-L6-v2")


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return list of embeddings, each a list of floats."""
    embeddings = embedding_model.encode(texts, normalize_embeddings=False)
    return embeddings.tolist()
