"""Score Langfuse traces produced by real usage.

Complements the golden-set harness: this judges answers the application
actually gave, so it covers questions nobody thought to write down.

    python scripts/score_traces.py --limit 20
    python scripts/score_traces.py --trace-id 3e547d0d2edba1fc65c836fc1376916b
    python scripts/score_traces.py --limit 50 --rescore
"""

import argparse
import asyncio
import os
import sys
import warnings
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas")

from app.config import settings  # noqa: E402
from app.core.logging import get_logger  # noqa: E402
from evals.generation import evaluator_model_name  # noqa: E402

logger = get_logger(__name__)

SCORE_NAMES = ("faithfulness", "answer_relevancy")


@lru_cache(maxsize=1)
def get_langfuse():
    from langfuse import Langfuse

    return Langfuse()


@lru_cache(maxsize=1)
def get_metrics():
    """Build the judges on first use, not at import.

    Constructing these at module scope meant an unreachable model server broke
    the script before it could report anything useful.
    """
    from openai import AsyncOpenAI
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

    base_url = os.getenv("OLLAMA_BASE_URL") or f"{settings.ollama_host.rstrip('/')}/v1"
    embed_model = os.getenv("EVAL_EMBED_MODEL", "nomic-embed-text")

    # Ollama's OpenAI-compatible endpoint; the key is required but unused.
    client = AsyncOpenAI(base_url=base_url, api_key="ollama")
    llm = llm_factory(evaluator_model_name(), client=client)
    embeddings = embedding_factory("openai", model=embed_model, client=client)

    return Faithfulness(llm=llm), AnswerRelevancy(llm=llm, embeddings=embeddings)


def extract_exchange(trace) -> tuple[str | None, str | None, list[str]]:
    """Pull question, answer and contexts out of a trace's recorded I/O."""
    question = answer = None
    contexts: list[str] = []

    if trace.input:
        question = trace.input.get("question") or (
            trace.input.get("args", [None])[0] if trace.input.get("args") else None
        )
    if trace.output:
        answer = trace.output.get("answer")
        contexts = [
            s.get("text_preview", "") for s in trace.output.get("sources", []) or []
        ]
    return question, answer, contexts


async def score_exchange(question: str, answer: str, contexts: list[str]) -> dict:
    faithfulness_metric, relevancy_metric = get_metrics()
    scores: dict[str, float] = {}

    try:
        result = await faithfulness_metric.ascore(
            user_input=question, response=answer, retrieved_contexts=contexts
        )
        scores["faithfulness"] = result.value
    except Exception as exc:
        logger.warning("faithfulness failed", error=str(exc))

    try:
        result = await relevancy_metric.ascore(user_input=question, response=answer)
        scores["answer_relevancy"] = result.value
    except Exception as exc:
        logger.warning("answer relevancy failed", error=str(exc))

    return scores


async def score_trace(trace, rescore: bool = False) -> bool:
    existing = {s.name for s in (trace.scores or [])}
    if not rescore and existing & set(SCORE_NAMES):
        logger.info("trace already scored, skipping", trace_id=trace.id)
        return False

    question, answer, contexts = extract_exchange(trace)
    if not question or not answer or not contexts:
        logger.warning("trace is missing question, answer or contexts", trace_id=trace.id)
        return False

    scores = await score_exchange(question, answer, contexts)
    if not scores:
        return False

    client = get_langfuse()
    for name, value in scores.items():
        if value is not None:
            client.create_score(
                trace_id=trace.id,
                name=name,
                value=float(value),
                comment="Automated live scoring",
            )
    client.flush()
    logger.info("trace scored", trace_id=trace.id, **scores)
    return True


async def main(args) -> int:
    client = get_langfuse()

    if args.trace_id:
        traces = [client.api.trace.get(args.trace_id)]
    else:
        listing = client.api.trace.list(limit=args.limit, name=args.name)
        if not listing.data:
            print(f"No traces named {args.name!r} found.", file=sys.stderr)
            return 1
        traces = [client.api.trace.get(t.id) for t in listing.data]

    scored = 0
    for trace in traces:
        if await score_trace(trace, rescore=args.rescore):
            scored += 1

    print(f"Scored {scored} of {len(traces)} trace(s).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-id", default=None, help="score one specific trace")
    parser.add_argument("--limit", type=int, default=10, help="how many recent traces")
    parser.add_argument("--name", default="answer_question", help="trace name filter")
    parser.add_argument(
        "--rescore", action="store_true", help="score traces that already have scores"
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(build_parser().parse_args())))
