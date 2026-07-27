"""Answer-quality evaluation over the golden set.

Runs each question through the full QA path, then scores the answers with
Ragas and pushes the results to Langfuse.

Retrieval quality is measured separately and should be checked first
(`python -m evals.cli run`): a low faithfulness score caused by missing
context is a retrieval problem, not a generation one.

    python scripts/evaluate.py --limit 10
    python scripts/evaluate.py --backend openai
"""

import argparse
import asyncio
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import Dataset  # noqa: E402
from langfuse import get_client, observe  # noqa: E402
from ragas import evaluate  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402
from ragas.metrics import (  # noqa: E402
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from ragas.run_config import RunConfig  # noqa: E402

from app.core.logging import get_logger  # noqa: E402
from app.dependencies import get_qa_service  # noqa: E402
from evals.dataset import load_dataset  # noqa: E402
from evals.generation import evaluator_host, evaluator_model_name  # noqa: E402
from evals.metrics import mean_metrics  # noqa: E402
from evals.text_metrics import score_answers  # noqa: E402

logger = get_logger(__name__)

METRIC_NAMES = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
# Reference-based scores, kept apart from the judge scores above: these compare
# the answer against a written reference, not against the retrieved context.
REFERENCE_METRIC_NAMES = ("rouge1_f", "rouge2_f", "rougeL_f", "bertscore_f")
REPORT_PATH = Path("evals/results/generation.md")


def build_evaluator_llm(backend: str):
    if backend == "openai":
        from langchain_openai import ChatOpenAI

        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set but --backend openai was given")
        return LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))

    from langchain_ollama import ChatOllama

    # Read from settings so EVAL_OLLAMA_MODEL / EVAL_OLLAMA_HOST apply.
    return LangchainLLMWrapper(
        ChatOllama(
            model=evaluator_model_name(), base_url=evaluator_host(), temperature=0
        )
    )


def build_evaluator_embeddings(backend: str):
    if backend == "openai":
        from langchain_openai import OpenAIEmbeddings

        return LangchainEmbeddingsWrapper(OpenAIEmbeddings())

    from langchain_huggingface import HuggingFaceEmbeddings

    return LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            encode_kwargs={"normalize_embeddings": False},
        )
    )


@observe(name="answer_question")
async def answer_one(item, top_k: int):
    """Answer one golden question, capturing the trace so scores can attach."""
    client = get_client()
    result = await get_qa_service().answer_question(item.question, top_k=top_k)
    return {
        "question": item.question,
        "answer": result["answer"],
        "contexts": [s["text_preview"] for s in result["sources"]],
        "ground_truth_answer": item.ground_truth_answer,
        "ground_truth_contexts": item.ground_truth_contexts,
        "trace_id": client.get_current_trace_id(),
    }


def safe_mean(values) -> float:
    clean = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(clean) / len(clean) if clean else math.nan


def push_scores(client, per_sample, results) -> None:
    """Attach per-question scores to their traces, tolerating a missing backend."""
    for index, scores in enumerate(per_sample):
        trace_id = results[index].get("trace_id")
        if not trace_id:
            continue
        for name in METRIC_NAMES:
            value = scores.get(name)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                continue
            try:
                client.create_score(
                    trace_id=trace_id, name=name, value=float(value), comment="Ragas"
                )
            except Exception as exc:
                logger.warning("could not push score", error=str(exc))
    try:
        client.flush()
    except Exception:
        pass


def push_reference_scores(client, rows, results) -> None:
    """Attach the reference-based scores to the same traces as the judge scores."""
    for index, scores in enumerate(rows):
        trace_id = results[index].get("trace_id")
        if not trace_id:
            continue
        for name in REFERENCE_METRIC_NAMES:
            value = scores.get(name)
            if value is None or math.isnan(value):
                continue
            try:
                client.create_score(
                    trace_id=trace_id,
                    name=name,
                    value=float(value),
                    comment="reference-based",
                )
            except Exception as exc:
                logger.warning("could not push score", error=str(exc))


def _rows(names, means) -> str:
    return "\n".join(
        f"| {name.replace('_', ' ').title()} | {_fmt(means.get(name))} |"
        for name in names
    )


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.3f}"


def write_report(
    means: dict[str, float],
    reference_means: dict[str, float],
    backend: str,
    n: int,
    n_referenced: int,
) -> Path:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    reference_section = ""
    if n_referenced:
        reference_section = (
            "\n## Against the reference answer\n\n"
            "| Metric | Value |\n|---|---|\n"
            f"{_rows(REFERENCE_METRIC_NAMES, reference_means)}\n\n"
            f"Scored on the {n_referenced} of {n} question(s) that have a "
            "reference answer.\n\n"
            "BERTScore here uses the local MiniLM encoder with no baseline "
            "rescaling, so it is not comparable to published figures, which "
            "use roberta-large. Compare it between runs, not against a paper.\n"
        )

    REPORT_PATH.write_text(
        "# Answer quality\n\n"
        "## Judged against the retrieved context\n\n"
        "| Metric | Value |\n|---|---|\n"
        f"{_rows(METRIC_NAMES, means)}\n"
        f"{reference_section}\n"
        f"Backend: {backend}. Questions: {n}.\n\n"
        "Retrieval quality is measured separately by `python -m evals.cli run`; "
        "check it first, since missing context shows up here as low faithfulness.\n",
        encoding="utf-8",
    )
    return REPORT_PATH


async def main(args) -> int:
    dataset = load_dataset(args.input)
    items = dataset.items[: args.limit] if args.limit else dataset.items
    if not items:
        print("Golden set is empty.", file=sys.stderr)
        return 1

    print(f"Answering {len(items)} questions (of {len(dataset)} in the set)...")
    results = []
    for index, item in enumerate(items, start=1):
        results.append(await answer_one(item, args.top_k))
        print(f"  [{index}/{len(items)}] {item.question[:70]}")

    hf_dataset = Dataset.from_dict(
        {
            "question": [r["question"] for r in results],
            "answer": [r["answer"] for r in results],
            "contexts": [r["contexts"] for r in results],
            "ground_truth": [r["ground_truth_answer"] for r in results],
        }
    )

    print(f"Scoring with backend: {args.backend}")
    result = evaluate(
        hf_dataset,
        metrics=[Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()],
        llm=build_evaluator_llm(args.backend),
        embeddings=build_evaluator_embeddings(args.backend),
        run_config=RunConfig(max_workers=args.workers, max_wait=180, timeout=180),
    )

    client = get_client()
    push_scores(client, result.scores, results)

    means = {name: safe_mean(result[name]) for name in METRIC_NAMES}
    for name, value in means.items():
        print(f"{name.replace('_', ' ').title():<20} {_fmt(value)}")

    # Reference-based scoring is separate from the judges above and cheap by
    # comparison: no LLM call, one batched pass through the local encoder.
    reference_rows = score_answers(
        [r["answer"] for r in results],
        [r["ground_truth_answer"] for r in results],
        with_bertscore=not args.no_bertscore,
    )
    n_referenced = sum(
        1 for r in results if (r["ground_truth_answer"] or "").strip()
    )
    reference_means = mean_metrics(reference_rows)
    if n_referenced:
        push_reference_scores(client, reference_rows, results)
        print()
        for name in REFERENCE_METRIC_NAMES:
            print(f"{name.replace('_', ' ').title():<20} {_fmt(reference_means.get(name))}")
        if n_referenced < len(results):
            print(
                f"({n_referenced} of {len(results)} questions have a reference "
                "answer; the rest are skipped rather than scored zero.)"
            )
    else:
        print("\nNo question has a reference answer; skipping ROUGE and BERTScore.")

    try:
        client.flush()
    except Exception:
        pass

    print(
        "Report written to "
        f"{write_report(means, reference_means, args.backend, len(results), n_referenced)}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None, help="golden dataset path")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="evaluate only the first N questions (default: all)",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--backend", choices=("local", "openai"), default="local")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--no-bertscore",
        action="store_true",
        help="skip BERTScore and report ROUGE only (avoids loading the encoder)",
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(build_parser().parse_args())))
