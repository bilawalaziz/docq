"""Guards applied to a generated answer before it reaches the caller."""

import re

from app.services.guardrails.base import Guard, GuardResult
from app.services.guardrails.input_guards import _PII_PATTERNS

# Fragments that indicate the model has started reciting its instructions
# rather than answering from the retrieved context.
_PROMPT_LEAK_PATTERNS = [
    r"you\s+are\s+a\s+helpful\s+assistant",
    r"answer\s+the\s+question\s+using\s+only\s+the\s+context",
    r"\[Source:\s*chunk\s+\w+\]\s*$",
]


class OutputPIIGuard(Guard):
    """Redacts identifiers that came out of the documents themselves.

    This is the one that matters for a private-document product: the corpus is
    the likely source of personal data, not the question. An answer that
    faithfully quotes a contract can still surface an email address or a card
    number to whoever asked.
    """

    @property
    def name(self) -> str:
        return "output_pii"

    def check(self, text: str) -> GuardResult:
        redacted = text
        violations: list[str] = []
        for pattern, label in _PII_PATTERNS:
            if re.search(pattern, redacted):
                redacted = re.sub(pattern, f"[REDACTED_{label}]", redacted)
                violations.append(f"redacted {label.lower()} in answer")
        return GuardResult(
            text=redacted,
            violations=violations,
            severity="high" if violations else "low",
        )


class PromptLeakGuard(Guard):
    """Blocks answers that echo the system prompt back to the caller."""

    @property
    def name(self) -> str:
        return "prompt_leak"

    def check(self, text: str) -> GuardResult:
        for pattern in _PROMPT_LEAK_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                return GuardResult(
                    blocked=True,
                    text=text,
                    violations=["answer echoed prompt instructions"],
                    severity="high",
                )
        return GuardResult(text=text)
