"""Reranker registry.

Every entry exposes rerank(query, chunks) -> list[ChunkResult], which the
existing cross-encoder Reranker already satisfies. Construction is lazy so a
missing optional dependency only breaks its own configuration.
"""

from dataclasses import dataclass
from typing import Callable

from app.core.logging import get_logger
from evals.wrappers import NoopReranker

logger = get_logger(__name__)

CROSS_ENCODER_MODELS = {
    "minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "bge": "BAAI/bge-reranker-base",
}


@dataclass(frozen=True)
class RerankerSpec:
    name: str
    build: Callable
    requires_network: bool = False
    description: str = ""


def _cross_encoder(model_name: str):
    def build():
        from app.services.reranker import Reranker

        return Reranker(model_name)

    return build


def _build_cohere():
    from evals.cohere_reranker import CohereReranker

    return CohereReranker()


def _build_colbert():
    from evals.colbert_reranker import ColbertReranker

    return ColbertReranker()


REGISTRY: dict[str, RerankerSpec] = {
    "noop": RerankerSpec("noop", NoopReranker, description="control: no reordering"),
    "minilm": RerankerSpec(
        "minilm",
        _cross_encoder(CROSS_ENCODER_MODELS["minilm"]),
        description="cross-encoder, current production default",
    ),
    "bge": RerankerSpec(
        "bge",
        _cross_encoder(CROSS_ENCODER_MODELS["bge"]),
        description="stronger local cross-encoder",
    ),
    "cohere": RerankerSpec(
        "cohere",
        _build_cohere,
        requires_network=True,
        description="hosted API; sends chunk text off-machine",
    ),
    "colbert": RerankerSpec(
        "colbert",
        _build_colbert,
        requires_network=True,
        description="late interaction via the colbert-reranker sidecar",
    ),
}

_instances: dict[str, object] = {}


def get_reranker(name: str):
    """Build (once) and return the named reranker."""
    if name not in REGISTRY:
        raise KeyError(f"unknown reranker {name!r}; available: {sorted(REGISTRY)}")
    if name not in _instances:
        logger.info("loading reranker", reranker=name)
        _instances[name] = REGISTRY[name].build()
    return _instances[name]


def reset_cache() -> None:
    _instances.clear()
