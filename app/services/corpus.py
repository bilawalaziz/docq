from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# Bumped on each finished upload; unfiltered cached answers are keyed by it.
VERSION_KEY = "docq:corpus_version"

_async_client = None


def bump_version(client=None) -> None:
    """Worker side. Never raises: a missed bump only leaves answers to expire."""
    try:
        if client is None:
            import redis

            client = redis.Redis.from_url(settings.myredis_url)
        client.incr(VERSION_KEY)
    except Exception:
        logger.warning("corpus version bump failed", exc_info=True)


async def current_version(client=None) -> int:
    """API side. Raises on failure so the cache is bypassed rather than trusted."""
    global _async_client
    if client is None:
        if _async_client is None:
            from redis import asyncio as aioredis

            _async_client = aioredis.from_url(settings.myredis_url)
        client = _async_client
    value = await client.get(VERSION_KEY)
    return int(value) if value is not None else 0
