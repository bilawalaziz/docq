# An unknown cost is None, never 0.0: a billed request must not look free.

from dataclasses import dataclass

# Providers billed per token by someone else. Anything not listed here is
# assumed self-hosted.
HOSTED_PROVIDERS = frozenset({"openai", "bedrock"})


# Amazon Bedrock on-demand, us-east-1, AWS price list of 2026-12-04, USD per million
# tokens (input, output). Keyed by Ollama tag; bare tags are Ollama's defaults.
CLOUD_EQUIVALENTS = {
    "llama3.2:1b": ("Bedrock Llama 3.2 1B Instruct", 0.10, 0.10),
    "llama3.2:3b": ("Bedrock Llama 3.2 3B Instruct", 0.15, 0.15),
    "llama3.2": ("Bedrock Llama 3.2 3B Instruct", 0.15, 0.15),
    "llama3.2:latest": ("Bedrock Llama 3.2 3B Instruct", 0.15, 0.15),
    "llama3.1:8b": ("Bedrock Llama 3.1 8B Instruct", 0.22, 0.22),
    "llama3.1": ("Bedrock Llama 3.1 8B Instruct", 0.22, 0.22),
    "llama3.1:latest": ("Bedrock Llama 3.1 8B Instruct", 0.22, 0.22),
}


def cloud_equivalent(model: str, input_tokens: int, output_tokens: int) -> dict | None:
    """What a hosted copy of this self-hosted model would have charged."""
    entry = CLOUD_EQUIVALENTS.get(model.lower())
    if entry is None:
        return None
    priced_as, input_rate, output_rate = entry
    input_usd = input_tokens * input_rate / 1_000_000
    output_usd = output_tokens * output_rate / 1_000_000
    return {
        "usd": input_usd + output_usd,
        "input_usd": input_usd,
        "output_usd": output_usd,
        "priced_as": priced_as,
    }


@dataclass(frozen=True)
class Cost:
    usd: float | None
    basis: str  # local | priced | unknown

    def as_dict(self) -> dict:
        return {"usd": self.usd, "basis": self.basis}


def estimate_cost(
    provider: str,
    input_tokens: int,
    output_tokens: int,
    input_per_mtok: float = 0.0,
    output_per_mtok: float = 0.0,
) -> Cost:
    """Cost of one request, given token counts and configured rates.

    Rates are per million tokens, which is how every vendor quotes them; taking
    them in the same unit avoids a factor-of-a-million transcription error.
    """
    if provider.lower() not in HOSTED_PROVIDERS:
        return Cost(0.0, "local")

    if input_per_mtok <= 0 and output_per_mtok <= 0:
        return Cost(None, "unknown")

    usd = (
        input_tokens * input_per_mtok + output_tokens * output_per_mtok
    ) / 1_000_000
    return Cost(usd, "priced")
