import re
from typing import Any

from langfuse import Langfuse

from app.config import settings
from app.core.logging import get_logger
from app.services.guardrails.input_guards import _PII_PATTERNS

logger = get_logger(__name__)


def mask_pii(*, data: Any, **kwargs: Any) -> Any:
    """Redact identifiers from everything sent to Langfuse, guardrails on or off."""
    if isinstance(data, str):
        for pattern, label in _PII_PATTERNS:
            data = re.sub(pattern, f"[REDACTED_{label}]", data)
        return data
    if isinstance(data, dict):
        return {key: mask_pii(data=value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask_pii(data=value) for value in data]
    if hasattr(data, "model_dump"):
        return mask_pii(data=data.model_dump())
    return data


def query_scores(result: dict) -> list[tuple[str, float, str]]:
    """Signals every answer carries, as (name, value, data_type) trace scores."""
    stats = result.get("stats") or {}
    guards = stats.get("guards") or {}
    cache = stats.get("cache") or {}
    confidence = stats.get("confidence") or {}
    scores = [
        (
            "returned_sources",
            float(bool(result.get("sources")) and not result.get("blocked")),
            "BOOLEAN",
        ),
        (
            "guardrail_triggered",
            float(any(guards.get(k) for k in ("input", "context", "output"))),
            "BOOLEAN",
        ),
    ]
    if cache.get("status") in ("hit", "miss"):
        scores.append(("cache_hit", float(cache["status"] == "hit"), "BOOLEAN"))
    if confidence.get("top_relevance") is not None:
        scores.append(
            ("retrieval_top_relevance", float(confidence["top_relevance"]), "NUMERIC")
        )
    return scores


def tracing_enabled() -> bool:
    return bool(
        settings.langfuse_enabled
        and settings.langfuse_public_key
        and settings.langfuse_secret_key
    )


def setup_tracing() -> Langfuse:
    """Create the process's Langfuse client; must run before any get_client() call."""
    # The SDK keeps the first client per key, so a get_client() before this would
    # create one without the mask.
    client = Langfuse(
        public_key=settings.langfuse_public_key or None,
        secret_key=settings.langfuse_secret_key or None,
        base_url=settings.langfuse_host,
        tracing_enabled=tracing_enabled(),
        mask=mask_pii,
    )
    if not tracing_enabled():
        logger.info("langfuse tracing disabled")
        return client
    try:
        if client.auth_check():
            logger.info("langfuse connection verified", host=settings.langfuse_host)
    except Exception as e:
        logger.warning("langfuse unreachable, traces will be dropped", error=str(e))
    return client
