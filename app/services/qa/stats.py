"""Per-request statistics for an answered question.

What a user needs to judge an answer is not just the text: how relevant the
retrieved passages actually were, how long each stage took, and what the
request cost. Those three come from different places, so they are assembled
here rather than inline in the service.

Scores are the retriever's own fused relevance, not a calibrated probability.
They are comparable between chunks in one response and between runs of the same
configuration; they are not comparable across retrievers, since each normalises
over the candidates it fetched.
"""

from app.services.retrieval.base import ChunkResult


def summarize_retrieval(
    chunks: list[ChunkResult],
    retriever: str = "",
    reranker: str = "",
) -> dict:
    """Relevance spread over the chunks that were actually used.

    The spread is worth as much as the top score: a set where every chunk
    scores 0.8 means retrieval found a consistent seam, and one that runs
    0.9 down to 0.1 means most of the context is padding the prompt without
    contributing to the answer.
    """
    scores = [c.score for c in chunks if c.score is not None]
    summary = {
        "chunks": len(chunks),
        "documents": len({c.document_id for c in chunks if c.document_id}),
        "retriever": retriever,
        "reranker": reranker or "none",
        "top_score": None,
        "mean_score": None,
        "min_score": None,
        "score_spread": None,
    }
    if scores:
        summary["top_score"] = max(scores)
        summary["mean_score"] = sum(scores) / len(scores)
        summary["min_score"] = min(scores)
        summary["score_spread"] = max(scores) - min(scores)
    return summary


class Stopwatch:
    """Accumulates per-stage elapsed times in milliseconds.

    A single total tells you a request was slow; the breakdown tells you
    whether to look at retrieval or the model, which is the only reason to
    measure it at all.
    """

    def __init__(self):
        self._timings: dict[str, float] = {}

    def record(self, stage: str, started: float, now: float) -> None:
        self._timings[stage] = (now - started) * 1000

    def as_dict(self, total_ms: float) -> dict:
        return {**self._timings, "total": total_ms}
