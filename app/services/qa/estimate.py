import json
import statistics

from app.config import settings
from app.core.logging import get_logger
from app.services.llm.pricing import HOSTED_PROVIDERS, cloud_equivalent, estimate_cost

logger = get_logger(__name__)

HISTORY_SIZE = 200
# Used until the model has answered at least once; ~4 characters per token is the usual
# English ratio, 250 output tokens a mid-length answer from the qa-default prompt.
DEFAULT_CHARS_PER_TOKEN = 4.0
DEFAULT_OUTPUT_TOKENS = (150, 250, 400)


class GenerationHistory:
    """Recent generations per model, kept in Valkey so every API worker shares them."""

    def __init__(self, client=None, size: int = HISTORY_SIZE):
        self._client = client
        self.size = size

    def _get_client(self):
        if self._client is None:
            from redis import asyncio as aioredis

            self._client = aioredis.from_url(settings.myredis_url)
        return self._client

    @staticmethod
    def _key(model: str) -> str:
        return f"docq:generation_history:{model}"

    async def record(self, model: str, sample: dict) -> None:
        try:
            client = self._get_client()
            await client.lpush(self._key(model), json.dumps(sample))
            await client.ltrim(self._key(model), 0, self.size - 1)
        except Exception:
            logger.warning("generation history write failed", exc_info=True)

    async def samples(self, model: str) -> list[dict]:
        try:
            raw = await self._get_client().lrange(self._key(model), 0, self.size - 1)
        except Exception:
            logger.warning("generation history read failed", exc_info=True)
            return []
        return [json.loads(r) for r in raw]


def _spread(values: list[float]) -> tuple[float, float, float]:
    """10th percentile, median, 90th: answer length varies more than the quartiles show."""
    if len(values) < 2:
        return values[0], values[0], values[0]
    deciles = statistics.quantiles(values, n=10, method="inclusive")
    return deciles[0], statistics.median(values), deciles[-1]


def estimate_generation(prompt_chars: int, samples: list[dict]) -> dict:
    """Tokens and milliseconds a generation is likely to take, from past generations."""
    ratios = [
        s["prompt_chars"] / s["input_tokens"]
        for s in samples
        if s.get("prompt_chars") and s.get("input_tokens")
    ]
    chars_per_token = statistics.median(ratios) if ratios else DEFAULT_CHARS_PER_TOKEN
    input_tokens = round(prompt_chars / chars_per_token)

    outputs = [s["output_tokens"] for s in samples if s.get("output_tokens")]
    output = _spread(outputs) if outputs else DEFAULT_OUTPUT_TOKENS

    # Medians, so the first answer after a cold model load does not skew the rate.
    prefill = [
        s["ttft_ms"] / s["input_tokens"]
        for s in samples
        if s.get("ttft_ms") is not None and s.get("input_tokens")
    ]
    decode = [
        (s["generation_ms"] - s["ttft_ms"]) / s["output_tokens"]
        for s in samples
        if s.get("ttft_ms") is not None and s.get("output_tokens")
    ]
    if prefill and decode:
        per_input, per_output = statistics.median(prefill), statistics.median(decode)
    else:
        # Providers that report no first-token time: one rate for every token.
        flat = [
            s["generation_ms"] / (s["input_tokens"] + s["output_tokens"])
            for s in samples
            if s.get("generation_ms")
            and s.get("input_tokens")
            and s.get("output_tokens")
        ]
        per_input = per_output = statistics.median(flat) if flat else None

    ms = (
        tuple(input_tokens * per_input + o * per_output for o in output)
        if per_input is not None
        else None
    )
    return {
        "input_tokens": input_tokens,
        "output_tokens": tuple(round(o) for o in output),
        "generation_ms": ms,
        "samples": len(samples),
    }


def estimate_cost_range(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: tuple[int, int, int],
    input_per_mtok: float,
    output_per_mtok: float,
) -> dict:
    if provider.lower() in HOSTED_PROVIDERS:
        costs = [
            estimate_cost(provider, input_tokens, o, input_per_mtok, output_per_mtok)
            for o in output_tokens
        ]
        usd = None if costs[0].usd is None else tuple(c.usd for c in costs)
        return {"basis": costs[0].basis, "usd": usd, "cloud_equivalent_usd": None}
    twins = [cloud_equivalent(model, input_tokens, o) for o in output_tokens]
    return {
        "basis": "local",
        "usd": (0.0, 0.0, 0.0),
        "cloud_equivalent_usd": tuple(t["usd"] for t in twins) if twins[0] else None,
        "priced_as": twins[0]["priced_as"] if twins[0] else None,
    }
