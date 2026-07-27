"""Billed cost for a request, read back from Langfuse.

Langfuse computes cost server-side during ingestion: it matches a generation's
model name against its model catalogue and writes `cost_details` onto the
observation. That makes it the better number when it exists — it is the same
figure the dashboards bill against, and it stays right when a vendor changes
price without anyone editing this repo.

The catch is *when* it exists. Cost is calculated after the SDK has flushed the
trace and the server has processed it, so it is not available in the response
that produced it. Blocking a chat request on that round trip would trade a
visible latency hit for a number that is usually still null on first ask, which
is why the local estimate in `pricing.py` stays the synchronous default and
this is a follow-up lookup.

Two things return None rather than zero: a trace the server has not costed yet,
and a model Langfuse has no price for. A self-hosted Ollama model is the second
case unless a custom model price has been defined in the Langfuse UI — which is
the usual state, and the reason the local estimate is more informative for the
default setup.
"""

from app.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def _observation_cost(observation) -> float | None:
    """Total cost of one observation, preferring the current field."""
    details = getattr(observation, "cost_details", None) or {}
    total = details.get("total") if isinstance(details, dict) else None
    if total is not None:
        return float(total)

    # calculated_total_cost is deprecated but still populated by older servers.
    legacy = getattr(observation, "calculated_total_cost", None)
    return float(legacy) if legacy is not None else None


def fetch_trace_cost(trace_id: str) -> dict:
    """Sum the billed cost of every generation on a trace.

    Never raises: this is a nice-to-have on top of an answer that has already
    been returned, so an unreachable or unconfigured Langfuse degrades to
    "not available" rather than to an error.
    """
    result = {"usd": None, "basis": "unavailable", "observations": 0}
    if not settings.langfuse_enabled or not trace_id:
        return result

    try:
        from langfuse import get_client

        client = get_client()
        observations = client.api.observations.get_many(trace_id=trace_id).data
    except Exception as exc:
        logger.warning("could not read cost from langfuse", error=str(exc))
        return result

    costs = [c for c in (_observation_cost(o) for o in observations) if c is not None]
    if not costs:
        # The trace exists but nothing on it has a price: either not costed
        # yet, or a model Langfuse has no rate for.
        result["basis"] = "not_priced"
        return result

    result["usd"] = sum(costs)
    result["basis"] = "langfuse"
    result["observations"] = len(costs)
    return result
