"""Named retrieval configurations for evaluation and A/B comparison."""

from dataclasses import dataclass, field

from evals.rerankers import REGISTRY as RERANKER_REGISTRY
from evals.wrappers import CachedRetriever, RerankingRetriever


@dataclass(frozen=True)
class RetrievalConfig:
    name: str
    retriever: str = "hybrid"
    reranker: str | None = None
    top_k: int = 5
    candidate_multiplier: int = 4
    retriever_kwargs: dict = field(default_factory=dict)

    @property
    def requires_network(self) -> bool:
        if not self.reranker:
            return False
        return RERANKER_REGISTRY[self.reranker].requires_network


def _build_hybrid(**kwargs):
    from app.services.retrieval.hybrid import HybridRetriever

    return HybridRetriever(**kwargs)


def _build_vector(**kwargs):
    from app.services.retrieval.vector import VectorRetriever

    return VectorRetriever(**kwargs)


def _build_chroma(**kwargs):
    from app.services.retrieval.chroma import ChromaRetriever

    return ChromaRetriever(**kwargs)


# Imported lazily: importing a retriever pulls in the embedding model, which
# would load weights during test collection.
RETRIEVER_FACTORIES = {
    "hybrid": _build_hybrid,
    "vector": _build_vector,
    "chroma": _build_chroma,
}


REGISTRY: dict[str, RetrievalConfig] = {
    # Production parity: what the app does today at top_k.
    "hybrid-baseline": RetrievalConfig("hybrid-baseline"),
    # The correct control for reranker lift. Hybrid normalizes fusion scores
    # over the candidates it actually fetched, so retrieving 20 and truncating
    # to 5 is not the same ranking as retrieving 5. Comparing a reranker
    # against hybrid-baseline would credit it with that difference.
    "hybrid-pool-only": RetrievalConfig("hybrid-pool-only", reranker="noop"),
    "hybrid-minilm": RetrievalConfig("hybrid-minilm", reranker="minilm"),
    "hybrid-bge": RetrievalConfig("hybrid-bge", reranker="bge"),
    "hybrid-colbert": RetrievalConfig("hybrid-colbert", reranker="colbert"),
    "hybrid-cohere": RetrievalConfig("hybrid-cohere", reranker="cohere"),
    "vector-baseline": RetrievalConfig("vector-baseline", retriever="vector"),
    "vector-bge": RetrievalConfig("vector-bge", retriever="vector", reranker="bge"),
}


def build_retriever(config: RetrievalConfig, cache: dict | None = None):
    """Compose retriever -> cache -> reranker for one configuration."""
    if config.retriever not in RETRIEVER_FACTORIES:
        raise KeyError(
            f"unknown retriever {config.retriever!r}; "
            f"available: {sorted(RETRIEVER_FACTORIES)}"
        )

    retriever = RETRIEVER_FACTORIES[config.retriever](**config.retriever_kwargs)
    if cache is not None:
        retriever = CachedRetriever(retriever, cache, key=config.retriever)
    if config.reranker:
        from evals.rerankers import get_reranker

        retriever = RerankingRetriever(
            retriever, get_reranker(config.reranker), config.candidate_multiplier
        )
    return retriever


def resolve(names: list[str]) -> list[RetrievalConfig]:
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise KeyError(f"unknown config(s) {unknown}; available: {sorted(REGISTRY)}")
    return [REGISTRY[n] for n in names]
