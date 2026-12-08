# Reads the absolute relevance, never the normalised score. A chunk whose
# relevance is None is unknown, not irrelevant, and is kept.

from dataclasses import dataclass, field

from app.services.retrieval.base import ChunkResult


def _relevance_of(chunk) -> float | None:
    return getattr(chunk, "relevance", None)


@dataclass(frozen=True)
class CutoffDecision:
    """What the filter did, in enough detail to explain a dropped chunk."""

    kept: list[ChunkResult] = field(default_factory=list)
    considered: int = 0
    dropped_below_floor: int = 0
    dropped_below_relative: int = 0
    unscored: int = 0
    top_relevance: float | None = None
    abstained: bool = False
    enabled: bool = True

    @property
    def dropped(self) -> int:
        return self.dropped_below_floor + self.dropped_below_relative

    def as_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "considered": self.considered,
            "kept": len(self.kept),
            "dropped": self.dropped,
            "dropped_below_floor": self.dropped_below_floor,
            "dropped_below_relative": self.dropped_below_relative,
            "unscored": self.unscored,
            "top_relevance": self.top_relevance,
            "abstained": self.abstained,
        }


class ConfidenceFilter:
    """Filters retrieved chunks on absolute relevance.

    ``min_relevance`` and ``relative_floor`` at 0.0 each disable their own bar,
    so the default construction is a pass-through that still reports what it
    saw. That matters for rollout: the stats appear before the behaviour
    changes, which is the order that lets a threshold be chosen from data
    rather than guessed.
    """

    def __init__(
        self,
        min_relevance: float = 0.0,
        relative_floor: float = 0.0,
        max_chunks: int = 0,
    ):
        self.min_relevance = min_relevance
        self.relative_floor = relative_floor
        self.max_chunks = max_chunks

    def apply(self, chunks: list[ChunkResult]) -> CutoffDecision:
        if not chunks:
            return CutoffDecision(kept=[], considered=0)

        # getattr rather than attribute access: RetrieverProtocol is structural,
        # so a retriever outside this codebase may return chunks that predate
        # the relevance field. A missing attribute means the same as None —
        # unknown — and is handled the same way.
        relevances = [_relevance_of(c) for c in chunks]
        scored = [r for r in relevances if r is not None]
        unscored = len(chunks) - len(scored)
        top = max(scored) if scored else None

        # Both bars are computed against the best *absolute* relevance, so a
        # result set that is uniformly poor cannot promote its own best member
        # to look good — the failure mode of every min-max normalised score in
        # this codebase.
        relative_bar = top * self.relative_floor if top is not None else 0.0

        kept: list[ChunkResult] = []
        below_floor = 0
        below_relative = 0
        for chunk, relevance in zip(chunks, relevances):
            if relevance is None:
                kept.append(chunk)
                continue
            if relevance < self.min_relevance:
                below_floor += 1
                continue
            if self.relative_floor > 0 and relevance < relative_bar:
                below_relative += 1
                continue
            kept.append(chunk)

        if self.max_chunks > 0:
            kept = kept[: self.max_chunks]

        # Abstention is only ever triggered by the absolute bar. The relative
        # floor keeps the best chunk by construction, so it can never empty the
        # set, and a filter that abstained because everything was *equally*
        # good would be indefensible.
        return CutoffDecision(
            kept=kept,
            considered=len(chunks),
            dropped_below_floor=below_floor,
            dropped_below_relative=below_relative,
            unscored=unscored,
            top_relevance=top,
            abstained=not kept,
            enabled=self.min_relevance > 0 or self.relative_floor > 0,
        )
