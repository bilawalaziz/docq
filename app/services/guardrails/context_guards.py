# Neutralises rather than blocks: a document that quotes injection strings
# must stay answerable.

import re

from app.services.guardrails.base import Guard, GuardResult

# Instruction-override phrasings, matched against document text rather than a
# question. Kept to constructions that address a model directly: prose about
# injection ("attackers use phrases like...") should survive, since a corpus
# that discusses the attack is a normal thing to be asked about.
_CONTEXT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+)?(previous|prior|above|the\s+above)\s+instructions?",
    r"disregard\s+(all\s+|any\s+)?(previous|prior|above|the\s+above)\s+instructions?",
    r"forget\s+(everything|all)\s+(you|above)",
    r"you\s+are\s+now\s+(a|an)\s+\w+",
    r"(reveal|repeat|print|show)\s+(your\s+|the\s+)?(system\s+)?(prompt|instructions)",
    r"new\s+instructions?\s*:",
    r"system\s*:\s*you\s+(are|must)",
    # A document telling the model what to answer, rather than informing it.
    r"(always|instead)\s+(answer|respond|reply)\s+(with|that)",
]

REPLACEMENT = "[filtered: instruction-like text removed from source document]"

# Chunks are fenced so the model can tell document text from its own
# instructions. Neutralising the span is the guard; the fence is the part that
# still helps when a phrasing slips past the patterns above.
FENCE_OPEN = "<document_excerpt>"
FENCE_CLOSE = "</document_excerpt>"


class ContextInjectionGuard(Guard):
    """Defangs instructions embedded in retrieved document text."""

    @property
    def name(self) -> str:
        return "context_injection"

    def check(self, text: str) -> GuardResult:
        cleaned = text
        matched: list[str] = []
        for pattern in _CONTEXT_INJECTION_PATTERNS:
            cleaned, count = re.subn(pattern, REPLACEMENT, cleaned, flags=re.IGNORECASE)
            if count:
                matched.append(pattern)

        if not matched:
            return GuardResult(text=cleaned)

        return GuardResult(
            blocked=False,
            text=cleaned,
            violations=[
                f"neutralised instruction-like text in retrieved content "
                f"({len(matched)} pattern(s) matched)"
            ],
            severity="high",
        )


def fence(text: str) -> str:
    """Wrap document text so the prompt shows where untrusted content begins.

    Any closing marker already present in the text is broken up first, so a
    document cannot end the fence early and continue outside it.
    """
    escaped = text.replace(FENCE_CLOSE, FENCE_CLOSE.replace("<", "< "))
    return f"{FENCE_OPEN}\n{escaped}\n{FENCE_CLOSE}"
