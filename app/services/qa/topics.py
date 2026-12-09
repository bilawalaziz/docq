import math
import re
from functools import lru_cache

from app.config import settings

OTHER = "other"


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class TopicClassifier:
    """Nearest configured topic label for a question, by embedding similarity."""

    def __init__(self, topics: list[str], embed, min_similarity: float):
        # "storage (S3, EBS)" matches on the hint but is recorded as "storage".
        self.topics = topics
        self.names = [t.split(" (")[0].strip() for t in topics]
        self.embed = embed
        self.min_similarity = min_similarity
        self._vectors = None

    def classify(self, question: str) -> tuple[str, float]:
        if self._vectors is None:
            self._vectors = self.embed(self.topics)
        [vector] = self.embed([question])
        similarity, topic = max(
            (_cosine(vector, v), t) for v, t in zip(self._vectors, self.names)
        )
        return (topic if similarity >= self.min_similarity else OTHER), similarity


def parse_topics(value: str) -> list[str]:
    """Split on commas outside parentheses, so hints can list several services."""
    return [t.strip() for t in re.split(r",(?![^()]*\))", value) if t.strip()]


@lru_cache
def get_topic_classifier() -> TopicClassifier | None:
    topics = parse_topics(settings.trace_topics)
    if not topics:
        return None
    from app.services.embeddings import embed_texts

    return TopicClassifier(topics, embed_texts, settings.trace_topic_min_similarity)
