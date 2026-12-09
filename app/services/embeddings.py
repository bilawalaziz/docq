from sentence_transformers import SentenceTransformer
from app.core.logging import get_logger

logger = get_logger(__name__)

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
logger.info("local embedding model loaded", model=EMBEDDING_MODEL_NAME)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return list of embeddings, each a list of floats."""
    embeddings = embedding_model.encode(texts, normalize_embeddings=False)
    return embeddings.tolist()


def embedding_dimension() -> int:
    getter = getattr(embedding_model, "get_embedding_dimension", None)
    return (getter or embedding_model.get_sentence_embedding_dimension)()
