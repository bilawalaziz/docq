from langfuse import Langfuse, get_client
from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def init_langfuse() -> Langfuse:
    """Call once at app startup to verify connectivity."""
    client = get_client()
    try:
        # send a harmless request to check that the host is reachable and credentials work
        client.create_event(
            name="langfuse-init",
            metadata={"user": "testuser", "app": settings.app_name},
        )
        client.flush()
        logger.info("langfuse connection verified")
        return client
    except Exception as e:
        logger.warning(
            "langfuse connection failed, tracing will be disabled", error=str(e)
        )
