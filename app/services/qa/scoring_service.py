# app/services/scoring.py
from ragas import evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings as LCHuggingFaceEmbeddings
from datasets import Dataset
from langfuse import Langfuse
from app.core.logging import get_logger

logger = get_logger(__name__)

def get_evaluator_llm(model: str | None = None, base_url: str | None = None):
    # Defaults come from settings so EVAL_OLLAMA_MODEL / EVAL_OLLAMA_HOST take
    # effect; they were previously hardcoded here and the env vars did nothing.
    from evals.generation import evaluator_host, evaluator_model_name

    return LangchainLLMWrapper(
        ChatOllama(
            model=model or evaluator_model_name(),
            base_url=base_url or evaluator_host(),
            temperature=0,
        )
    )

def get_evaluator_embeddings():
    return LangchainEmbeddingsWrapper(
        LCHuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2", encode_kwargs={"normalize_embeddings": False})
    )

async def score_trace(trace_id: str, question: str, answer: str, contexts: list[str]):
    """Run Ragas evaluation on a single trace and push scores to Langfuse."""
    lf = Langfuse()
    evaluator_llm = get_evaluator_llm()
    evaluator_embeddings = get_evaluator_embeddings()
    run_config = RunConfig(max_workers=1, max_wait=300, timeout=300)

    ds = Dataset.from_dict({
        "question": [question],
        "answer": [answer],
        "contexts": [contexts],
    })
    result = evaluate(
        ds,
        metrics=[Faithfulness(), AnswerRelevancy()],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=run_config,
    )
    scores = result.scores[0]
    for metric in ["faithfulness", "answer_relevancy"]:
        val = scores.get(metric)
        if val is not None and val == val:  # not NaN
            lf.create_score(trace_id=trace_id, name=metric, value=float(val), comment="Automated scoring")
    lf.flush()
    return scores