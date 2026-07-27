from app.services.guardrails.base import CompositeGuard, Guard, GuardResult
from app.services.guardrails.input_guards import (
    MaxLengthGuard,
    PIIRedactionGuard,
    PromptInjectionGuard,
)
from app.services.guardrails.output_guards import OutputPIIGuard, PromptLeakGuard


def build_input_guard(max_query_chars: int = 2000) -> CompositeGuard:
    """Order matters: reject oversized input before spending regex passes on it,
    and screen for injection before redacting, so a blocked question is not
    quietly rewritten first."""
    return CompositeGuard(
        [
            MaxLengthGuard(max_chars=max_query_chars),
            PromptInjectionGuard(),
            PIIRedactionGuard(),
        ]
    )


def build_output_guard() -> CompositeGuard:
    return CompositeGuard([PromptLeakGuard(), OutputPIIGuard()])


__all__ = [
    "CompositeGuard",
    "Guard",
    "GuardResult",
    "MaxLengthGuard",
    "OutputPIIGuard",
    "PIIRedactionGuard",
    "PromptInjectionGuard",
    "PromptLeakGuard",
    "build_input_guard",
    "build_output_guard",
]
