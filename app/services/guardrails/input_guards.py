"""Guards applied to a question before it reaches retrieval or the model."""

import re

from app.services.guardrails.base import Guard, GuardResult

# Instruction-override attempts. Deliberately narrow: these match phrasings that
# have no natural reading as a question about a document. Broad heuristics on a
# document Q&A system produce false positives, and a guard that blocks real
# questions gets switched off, which protects nothing.
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions?",
    r"forget\s+(everything|all)\s+(you|above)",
    r"you\s+are\s+now\s+(a|an)\s+\w+",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"(print|show|repeat)\s+(your\s+)?(system\s+)?(prompt|instructions)",
]

_PII_PATTERNS: list[tuple[str, str]] = [
    (r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", "EMAIL"),
    # 13-19 digits, optionally separated, covering the common card lengths.
    (r"\b(?:\d[ -]*?){13,19}\b", "CARD"),
    (r"\b\d{3}-\d{2}-\d{4}\b", "SSN"),
]


class MaxLengthGuard(Guard):
    """Caps question length before it becomes an embedding and a prompt."""

    def __init__(self, max_chars: int = 2000):
        self._max_chars = max_chars

    @property
    def name(self) -> str:
        return "max_length"

    def check(self, text: str) -> GuardResult:
        if len(text) > self._max_chars:
            return GuardResult(
                blocked=True,
                text=text,
                violations=[f"question exceeds {self._max_chars} characters"],
                severity="low",
            )
        return GuardResult(text=text)


class PromptInjectionGuard(Guard):
    @property
    def name(self) -> str:
        return "prompt_injection"

    def check(self, text: str) -> GuardResult:
        for pattern in _INJECTION_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                return GuardResult(
                    blocked=True,
                    text=text,
                    violations=["possible prompt injection"],
                    severity="high",
                )
        return GuardResult(text=text)


class PIIRedactionGuard(Guard):
    """Redacts rather than blocks.

    Someone pasting an email address into a question is asking a legitimate
    question badly, not attacking the system. Blocking would lose the question;
    redacting keeps it answerable while keeping the identifier out of the
    prompt, the embedding and the trace.
    """

    @property
    def name(self) -> str:
        return "pii_redaction"

    def check(self, text: str) -> GuardResult:
        redacted = text
        violations: list[str] = []
        for pattern, label in _PII_PATTERNS:
            if re.search(pattern, redacted):
                redacted = re.sub(pattern, f"[REDACTED_{label}]", redacted)
                violations.append(f"redacted {label.lower()}")
        return GuardResult(
            text=redacted,
            violations=violations,
            severity="medium" if violations else "low",
        )
