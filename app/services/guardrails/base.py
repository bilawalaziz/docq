"""Guardrail contracts.

Guards are deliberately local and dependency-free. DocQ's premise is that a
private corpus never leaves the machine, so a guard that ships text to a
hosted moderation API would undermine the thing it is protecting.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class GuardResult:
    """Outcome of one guard.

    `blocked` stops the request. `text` is what downstream should use — a guard
    may redact without blocking, which is the common case for PII.
    """

    blocked: bool = False
    text: str = ""
    violations: list[str] = field(default_factory=list)
    severity: str = "low"  # low | medium | high

    @property
    def modified(self) -> bool:
        return bool(self.violations)


class Guard(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def check(self, text: str) -> GuardResult: ...


_SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2}


class CompositeGuard(Guard):
    """Runs guards in order, threading the text through each one.

    Redactions accumulate, so a later guard sees what an earlier one rewrote.
    The first block short-circuits: there is no reason to keep sanitising text
    that is not going to be used.
    """

    def __init__(self, guards: list[Guard]):
        self._guards = guards

    @property
    def name(self) -> str:
        return "composite"

    def check(self, text: str) -> GuardResult:
        result = GuardResult(text=text)
        for guard in self._guards:
            outcome = guard.check(result.text)
            result.text = outcome.text
            result.violations.extend(outcome.violations)
            if _SEVERITY_ORDER[outcome.severity] > _SEVERITY_ORDER[result.severity]:
                result.severity = outcome.severity
            if outcome.blocked:
                result.blocked = True
                return result
        return result
