"""Per-request cost estimation.

Three states, kept distinct because collapsing them misleads:

  local     a self-hosted model has no per-token price, so the API cost of a
            request is genuinely 0.0. That is not the same as free — the
            hardware and power are real — but nothing is billed per token.
  priced    a rate is configured, so the estimate is arithmetic on token counts.
  unknown   a hosted model with no configured rate. Reported as None, never as
            0.0: showing a paid request as costing nothing is worse than
            showing nothing at all.

Rates are configuration rather than a table baked into the source. Vendor
pricing changes without warning, and a stale constant that reads as authoritative
is the failure mode worth avoiding — a wrong number is harder to notice than a
missing one.
"""

from dataclasses import dataclass

# Providers billed per token by someone else. Anything not listed here is
# assumed self-hosted.
HOSTED_PROVIDERS = frozenset({"openai", "bedrock"})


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
