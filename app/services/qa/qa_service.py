import time
from datetime import datetime, timedelta, timezone

from typing import Any, Dict, List, Optional
from langfuse import get_client, observe
from langchain_core.prompts import PromptTemplate

from app.services.retrieval.base import ChunkResult
from app.services.text_utils import clean_text
from app.core.logging import get_logger

from app.services.cache.semantic import SemanticCache, fingerprint
from app.services.guardrails.base import Guard
from app.services.guardrails.context_guards import fence
from app.services.llm.base import LLMProvider, LLMUnavailable
from app.services.llm.pricing import HOSTED_PROVIDERS, cloud_equivalent, estimate_cost
from app.services.qa.confidence import ConfidenceFilter
from app.services.qa.estimate import (
    GenerationHistory,
    estimate_cost_range,
    estimate_generation,
)
from app.services.qa.prompt_manager import PromptManager, PromptNotFound
from app.services.qa.stats import Stopwatch, summarize_retrieval

logger = get_logger(__name__)


def _three(low, expected, high) -> dict:
    return {"low": low, "expected": expected, "high": high}


ABSTAIN_MESSAGE = (
    "No passage in your documents was relevant enough to answer that. "
    "Rather than guess from weak matches, no answer was generated."
)


class QAService:
    def __init__(
        self,
        retriever,
        prompt_manager: PromptManager,
        llm_provider: LLMProvider,
        input_guard: Guard | None = None,
        output_guard: Guard | None = None,
        context_guard: Guard | None = None,
        provider_name: str = "",
        input_price_per_mtok: float = 0.0,
        output_price_per_mtok: float = 0.0,
        confidence_filter: ConfidenceFilter | None = None,
        cache: SemanticCache | None = None,
        history: GenerationHistory | None = None,
    ):
        self.retriever = retriever
        self.prompt_manager = prompt_manager
        self.llm_provider = llm_provider
        self.input_guard = input_guard
        self.output_guard = output_guard
        self.context_guard = context_guard
        self.provider_name = provider_name
        self.input_price_per_mtok = input_price_per_mtok
        self.output_price_per_mtok = output_price_per_mtok
        # A filter with no thresholds set still reports what it saw, so the
        # stats are available before anything starts being dropped.
        self.confidence_filter = confidence_filter or ConfidenceFilter()
        self.cache = cache
        self.history = history

    @observe(name="run-rag-pipeline", as_type="chain", capture_input=False)
    async def answer_question(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] = None,
    ) -> dict:
        start = time.time()
        watch = Stopwatch()
        guard_violations = {"input": [], "context": [], "output": []}
        cache_state = {"status": "disabled"}
        cutoff = None
        get_client().update_current_span(
            input={"question": query, "top_k": top_k, "document_ids": document_ids}
        )

        # Screen the question before it becomes an embedding, a prompt and a
        # trace. Redactions apply to everything downstream.
        if self.input_guard is not None:
            stage = time.time()
            guarded = self._guard("input-guard", self.input_guard, query)
            watch.record("input_guard", stage, time.time())
            guard_violations["input"] = guarded.violations
            if guarded.violations:
                logger.warning(
                    "input guard triggered",
                    extra={
                        "violations": guarded.violations,
                        "severity": guarded.severity,
                        "blocked": guarded.blocked,
                    },
                )
            if guarded.blocked:
                return {
                    "answer": "That question could not be processed.",
                    "sources": [],
                    "processing_time_ms": (time.time() - start) * 1000,
                    "blocked": True,
                    "violations": guarded.violations,
                    "stats": self._stats(
                        watch, start, [], {}, guard_violations, cache_state, cutoff
                    ),
                }
            query = guarded.text

        # The template is fetched before the cache is consulted because it is
        # part of the cache key: editing the prompt has to invalidate answers
        # produced by the old one.
        template = self._get_template()
        prepared = None

        if self.cache is not None:
            stage = time.time()
            # One embedding serves both the lookup and, on a miss, the write.
            with get_client().start_as_current_observation(
                as_type="embedding",
                name="embed-question",
                model=self.cache.embedding_model,
                input=query,
            ) as span:
                prepared = await self.cache.prepare(
                    question=query,
                    model=self.llm_provider.model_name,
                    prompt_fingerprint=fingerprint(template.template),
                    top_k=top_k,
                    document_ids=document_ids,
                )
                span.update(
                    output={"dimensions": len(prepared.vector)} if prepared else None
                )
            with get_client().start_as_current_observation(
                as_type="retriever", name="lookup-semantic-cache", input=query
            ) as span:
                lookup = (
                    await self.cache.search(prepared.namespace, query, prepared.vector)
                    if prepared is not None
                    else None
                )
                span.update(output=self._describe_lookup(lookup))
            watch.record("cache_lookup", stage, time.time())
            if lookup is not None and lookup.hit is not None:
                hit = lookup.hit
                return {
                    "answer": hit.answer,
                    "sources": hit.sources,
                    "processing_time_ms": (time.time() - start) * 1000,
                    "stats": self._stats(
                        watch,
                        start,
                        [],
                        {},
                        guard_violations,
                        hit.as_dict(),
                        cutoff,
                    ),
                }
            cache_state = {
                "status": lookup.status if lookup else "bypass",
                # Nearest similarity on a miss, for threshold tuning.
                "similarity": lookup.similarity if lookup else None,
            }
            if lookup is None or lookup.status == "bypass":
                # Not safe to reuse or store this time; the request runs uncached.
                prepared = None

        stage = time.time()
        results = await self._retrieve(query, top_k, document_ids)
        watch.record("retrieval", stage, time.time())
        if not results:
            return {
                "answer": "No relevant documents found.",
                "sources": [],
                "processing_time_ms": (time.time() - start) * 1000,
                "stats": self._stats(
                    watch, start, [], {}, guard_violations, cache_state, cutoff
                ),
            }

        # Drop weak candidates before they are paid for. Everything surviving
        # here goes into the prompt and is billed per token.
        stage = time.time()
        with get_client().start_as_current_observation(
            name="apply-confidence-cutoff"
        ) as span:
            cutoff = self.confidence_filter.apply(results)
            span.update(output=cutoff.as_dict())
        watch.record("confidence", stage, time.time())
        if cutoff.abstained:
            logger.info(
                "confidence cutoff abstained",
                extra={
                    "considered": cutoff.considered,
                    "top_relevance": cutoff.top_relevance,
                },
            )
            return {
                "answer": ABSTAIN_MESSAGE,
                "sources": [],
                "processing_time_ms": (time.time() - start) * 1000,
                "stats": self._stats(
                    watch, start, [], {}, guard_violations, cache_state, cutoff
                ),
            }
        results = cutoff.kept

        # Build context, screening each chunk on the way in. Retrieved text is
        # the injection vector the input guard cannot see.
        stage = time.time()
        with get_client().start_as_current_observation(
            as_type="guardrail", name="context-guard"
        ) as span:
            context, context_violations = self._build_context(results)
            span.update(
                output={"chunks": len(results), "violations": context_violations},
                level="WARNING" if context_violations else "DEFAULT",
            )
        watch.record("context_guard", stage, time.time())
        guard_violations["context"] = context_violations

        prompt_text, langfuse_prompt = self._render_prompt(template, query, context)

        stage = time.time()
        answer, usage, llm_meta = await self._call_llm(
            prompt_text, query, context, langfuse_prompt
        )
        watch.record("generation", stage, time.time())
        if self.history is not None and usage:
            ttft_ms = llm_meta.get("time_to_first_token_ms")
            # Without model load time, so one cold start does not set the rate.
            load_ms = llm_meta.get("load_duration_ms") or 0.0
            await self.history.record(
                self.llm_provider.model_name,
                {
                    "prompt_chars": len(prompt_text),
                    "input_tokens": usage.get("input", 0),
                    "output_tokens": usage.get("output", 0),
                    "ttft_ms": ttft_ms - load_ms if ttft_ms is not None else None,
                    "generation_ms": (time.time() - stage) * 1000 - load_ms,
                },
            )
        generated = bool(answer and answer.strip())
        answer = (
            answer.strip()
            if generated
            else "My Lord, i could not answer, i looked into whole unviverse!"
        )

        # Screen the answer. The corpus is the likely source of personal data,
        # so this is the pass that matters for a private-document product.
        if self.output_guard is not None:
            stage = time.time()
            guarded = self._guard("output-guard", self.output_guard, answer)
            watch.record("output_guard", stage, time.time())
            guard_violations["output"] = guarded.violations
            if guarded.violations:
                logger.warning(
                    "output guard triggered",
                    extra={
                        "violations": guarded.violations,
                        "severity": guarded.severity,
                        "blocked": guarded.blocked,
                    },
                )
            if guarded.blocked:
                return {
                    "answer": "The generated answer was withheld.",
                    "sources": [],
                    "processing_time_ms": (time.time() - start) * 1000,
                    "blocked": True,
                    "violations": guarded.violations,
                    "stats": self._stats(
                        watch,
                        start,
                        results,
                        usage,
                        guard_violations,
                        cache_state,
                        cutoff,
                    ),
                }
            answer = guarded.text

        answer = answer.strip()
        sources = self._prepare_sources(results)
        stats = self._stats(
            watch, start, results, usage, guard_violations, cache_state, cutoff
        )

        # Only clean answers are stored; a failed LLM call raises before here.
        if self.cache is not None and prepared is not None and generated:
            with get_client().start_as_current_observation(
                name="store-in-semantic-cache"
            ) as span:
                span.update(output={"namespace": prepared.namespace})
                await self.cache.remember(
                    namespace=prepared.namespace,
                    question=query,
                    answer=answer,
                    sources=sources,
                    tokens=stats["tokens"]["total"],
                    usd=stats["cost"]["usd"],
                    cost_basis=stats["cost"]["basis"],
                    vector=prepared.vector,
                )

        return {
            "answer": answer,
            "sources": sources,
            "processing_time_ms": (time.time() - start) * 1000,
            "stats": stats,
        }

    def _stats(
        self,
        watch,
        start,
        chunks,
        usage,
        guard_violations,
        cache_state=None,
        cutoff=None,
    ) -> dict:
        input_tokens = (usage or {}).get("input", 0)
        output_tokens = (usage or {}).get("output", 0)
        cost = estimate_cost(
            self.provider_name,
            input_tokens,
            output_tokens,
            self.input_price_per_mtok,
            self.output_price_per_mtok,
        )
        cost = cost.as_dict()
        if cost["basis"] == "local" and output_tokens:
            cost["cloud_equivalent"] = cloud_equivalent(
                self.llm_provider.model_name, input_tokens, output_tokens
            )
        return {
            "timings_ms": watch.as_dict((time.time() - start) * 1000),
            "retrieval": summarize_retrieval(
                chunks,
                retriever=type(self.retriever).__name__,
                reranker=getattr(self.retriever, "reranker_name", "") or "",
            ),
            "tokens": {
                "input": input_tokens,
                "output": output_tokens,
                "total": (usage or {}).get("total", input_tokens + output_tokens),
            },
            "cost": cost,
            "model": {
                "provider": self.provider_name,
                "name": self.llm_provider.model_name,
            },
            "guards": guard_violations,
            "cache": cache_state or {"status": "disabled"},
            "confidence": cutoff.as_dict() if cutoff is not None else None,
        }

    async def estimate(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] = None,
    ) -> dict:
        """Time, tokens and cost of answering, from every stage except the model call."""
        start = time.perf_counter()
        if self.input_guard is not None:
            guarded = self._guard("input-guard", self.input_guard, query)
            if guarded.blocked:
                return self._estimate_result("blocked", start)
            query = guarded.text

        template = self._get_template()
        if self.cache is not None:
            prepared = await self.cache.prepare(
                question=query,
                model=self.llm_provider.model_name,
                prompt_fingerprint=fingerprint(template.template),
                top_k=top_k,
                document_ids=document_ids,
            )
            if prepared is not None:
                # Not counted, so estimating does not move the cache hit rate.
                lookup = await self.cache.search(
                    prepared.namespace, query, prepared.vector, count=False
                )
                if lookup.hit is not None:
                    return self._estimate_result("cache_hit", start)

        results = await self._retrieve(query, top_k, document_ids)
        if not results:
            return self._estimate_result("no_results", start)
        cutoff = self.confidence_filter.apply(results)
        if cutoff.abstained:
            return self._estimate_result("abstain", start)

        context, _ = self._build_context(cutoff.kept)
        prompt_text, _ = self._render_prompt(template, query, context)
        model = self.llm_provider.model_name
        samples = await self.history.samples(model) if self.history else []
        return self._estimate_result(
            "generate", start, estimate_generation(len(prompt_text), samples)
        )

    def _estimate_result(self, path: str, start: float, generation=None) -> dict:
        measured_ms = (time.perf_counter() - start) * 1000
        if generation is None:
            # Nothing would be generated, so the stages just run are the whole cost.
            seconds = measured_ms / 1000
            return {
                "path": path,
                "measured_ms": measured_ms,
                "seconds": _three(seconds, seconds, seconds),
                "tokens": None,
                "cost": {"basis": "none", "usd": _three(0.0, 0.0, 0.0)},
                "history_samples": 0,
            }
        cost = estimate_cost_range(
            self.provider_name,
            self.llm_provider.model_name,
            generation["input_tokens"],
            generation["output_tokens"],
            self.input_price_per_mtok,
            self.output_price_per_mtok,
        )
        ms = generation["generation_ms"]
        return {
            "path": path,
            "measured_ms": measured_ms,
            "seconds": _three(*[(measured_ms + m) / 1000 for m in ms]) if ms else None,
            "tokens": {
                "input": generation["input_tokens"],
                "output": _three(*generation["output_tokens"]),
            },
            "cost": {
                "basis": cost["basis"],
                "usd": _three(*cost["usd"]) if cost["usd"] else None,
                "cloud_equivalent_usd": (
                    _three(*cost["cloud_equivalent_usd"])
                    if cost.get("cloud_equivalent_usd")
                    else None
                ),
                "priced_as": cost.get("priced_as"),
            },
            "history_samples": generation["samples"],
        }

    @observe(name="search-passages", as_type="chain")
    async def search(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] = None,
    ) -> dict:
        """Retrieve without generating.

        This is the same guarded question path as ``answer_question`` minus the
        LLM call. It exists for callers that are themselves a model — an MCP
        client, for instance — where generating an answer here only to hand it
        to another model wastes a generation and hides the evidence.
        """
        start = time.time()

        if self.input_guard is not None:
            guarded = self._guard("input-guard", self.input_guard, query)
            if guarded.violations:
                logger.warning(
                    "input guard triggered on search",
                    extra={
                        "violations": guarded.violations,
                        "severity": guarded.severity,
                        "blocked": guarded.blocked,
                    },
                )
            if guarded.blocked:
                return {
                    "chunks": [],
                    "processing_time_ms": (time.time() - start) * 1000,
                    "blocked": True,
                    "violations": guarded.violations,
                }
            query = guarded.text

        results = await self._retrieve(query, top_k, document_ids)
        # The same cutoff applies here. A caller that is itself a model pays for
        # every chunk it is handed, so passing back passages retrieval judged
        # irrelevant just moves the waste one process along.
        results = self.confidence_filter.apply(results).kept

        return {
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "score": c.score,
                    "relevance": c.relevance,
                    "document_id": c.document_id,
                    "document_name": c.document_name,
                    # Full text, not the 300-char preview the answer path
                    # returns: a caller with no generated answer has nothing
                    # else to reason over.
                    "text": clean_text(c.text),
                }
                for c in results
            ],
            "processing_time_ms": (time.time() - start) * 1000,
            "blocked": False,
        }

    @staticmethod
    def _guard(name: str, guard, text: str):
        with get_client().start_as_current_observation(
            as_type="guardrail", name=name, input=text
        ) as span:
            result = guard.check(text)
            span.update(
                output={
                    "violations": result.violations,
                    "severity": result.severity,
                    "blocked": result.blocked,
                },
                level="WARNING" if result.violations else "DEFAULT",
            )
        return result

    async def _retrieve(self, query: str, top_k: int, document_ids) -> list:
        with get_client().start_as_current_observation(
            as_type="retriever",
            name="retrieve-context",
            input={"query": query, "top_k": top_k, "document_ids": document_ids},
            metadata={"retriever": type(self.retriever).__name__},
        ) as span:
            results = await self.retriever.retrieve(
                query, top_k=top_k, filter_doc_ids=document_ids
            )
            # Chunk text goes into the generation's prompt; here only what ranks it.
            span.update(
                output=[
                    {
                        "chunk_id": str(c.chunk_id),
                        "document": c.document_name,
                        "score": c.score,
                        "relevance": c.relevance,
                        "preview": clean_text(c.text)[:120],
                    }
                    for c in results
                ]
            )
        return results

    def _generation_cost(self, usage: dict) -> tuple[dict | None, dict]:
        """Cost to record on the generation, and where the figure comes from."""
        input_tokens = usage.get("input", 0)
        output_tokens = usage.get("output", 0)
        if self.provider_name.lower() in HOSTED_PROVIDERS:
            cost = estimate_cost(
                self.provider_name,
                input_tokens,
                output_tokens,
                self.input_price_per_mtok,
                self.output_price_per_mtok,
            )
            if cost.usd is None:
                # Left to Langfuse's own price for the model, if it has one.
                return None, {}
            return {"total": cost.usd}, {"cost_basis": "configured-rate"}
        twin = cloud_equivalent(
            self.llm_provider.model_name, input_tokens, output_tokens
        )
        if twin is None:
            return None, {"cost_basis": "local-unpriced"}
        return (
            {"input": twin["input_usd"], "output": twin["output_usd"]},
            {"cost_basis": "cloud-equivalent", "priced_as": twin["priced_as"]},
        )

    @staticmethod
    def _describe_lookup(lookup) -> dict:
        if lookup is None:
            return {"status": "bypass"}
        if lookup.hit is not None:
            return lookup.hit.as_dict()
        return {
            "status": lookup.status,
            "similarity": lookup.similarity,
            "reason": lookup.reason,
        }

    def _build_context(self, chunks: List[ChunkResult]) -> tuple[str, list[str]]:
        """Format retrieved chunks into a context string, screening each one.

        The guard neutralises instruction-like spans rather than dropping the
        chunk: a document that discusses prompt injection is a legitimate thing
        to ask about, and discarding it would answer the question worse while
        protecting nothing extra. The fence is belt-and-braces for phrasings
        the patterns do not catch.
        """
        parts = []
        violations: list[str] = []
        for chunk in chunks:
            text = chunk.text
            if self.context_guard is not None:
                guarded = self.context_guard.check(text)
                text = guarded.text
                if guarded.violations:
                    logger.warning(
                        "context guard triggered",
                        extra={
                            "violations": guarded.violations,
                            "severity": guarded.severity,
                            "chunk_id": str(chunk.chunk_id),
                        },
                    )
                    violations.extend(
                        f"chunk {chunk.chunk_id}: {v}" for v in guarded.violations
                    )
            parts.append(f"[Source: chunk {chunk.chunk_id}]\n{fence(text)}")
        return "\n\n".join(parts), violations

    def _get_template(self) -> PromptTemplate:
        """Fetch the prompt template.

        Split from rendering because the template's text is part of the
        semantic cache key, which has to be computed before retrieval runs.
        """
        try:
            return self.prompt_manager.get_prompt("qa-default")
        except PromptNotFound:
            logger.warning("prompt not found")
            return self.prompt_manager.get_prompt("qa-default")

    def _render_prompt(
        self, template: PromptTemplate, query: str, context: str
    ) -> tuple[str, Optional[object]]:
        langfuse_prompt = template.metadata.get("lf_prompt", None)
        return template.format(context=context, query=query), langfuse_prompt

    def _build_prompt(self, query: str, context: str) -> tuple[str, Optional[object]]:
        """get prompt template and formulate user prompt"""
        return self._render_prompt(self._get_template(), query, context)

    async def _call_llm(
        self,
        prompt: str,
        query: str,
        context: str,
        langfuse_prompt: Optional[object] = None,
    ) -> str:
        langfuse = get_client()
        gen_span_kwargs = {
            "as_type": "generation",
            "name": "generate-answer",
            "model": self.llm_provider.model_name,
            "input": [{"role": "user", "content": prompt}],
            "metadata": {"provider": self.provider_name},
        }

        if langfuse_prompt is not None:
            gen_span_kwargs["prompt"] = langfuse_prompt
            logger.info(
                f"calling llm model with langfuseprompt {langfuse_prompt.is_fallback}"
            )
        with langfuse.start_as_current_observation(**gen_span_kwargs) as gen_span:
            try:
                logger.info(f"calling llm model {self.llm_provider.model_name}")
                started = datetime.now(timezone.utc)
                answer, usage, metadata = await self.llm_provider.generate(prompt)
                cost_details, cost_note = self._generation_cost(usage or {})
                ttft_ms = (metadata or {}).get("time_to_first_token_ms")
                if gen_span:
                    gen_span.update(
                        output=answer,
                        usage_details=usage,
                        cost_details=cost_details,
                        completion_start_time=(
                            started + timedelta(milliseconds=ttft_ms)
                            if ttft_ms is not None
                            else None
                        ),
                        metadata={**(metadata or {}), **cost_note},
                    )
                return answer, usage, metadata or {}
            except Exception as e:
                logger.exception("failed llm call", model=self.llm_provider.model_name)
                if gen_span:
                    gen_span.update(
                        level="ERROR", status_message=f"{type(e).__name__}: {e}"
                    )
                # An error string would be shown with sources and cached.
                raise LLMUnavailable(self.llm_provider.model_name) from e

    def _prepare_sources(self, chunks: List[ChunkResult]) -> List[Dict[str, Any]]:
        return [
            {
                "chunk_id": c.chunk_id,
                "score": c.score,
                "relevance": c.relevance,
                "document_name": c.document_name,
                "text_preview": clean_text(c.text)[:300],
            }
            for c in chunks
        ]

    @property
    def client(self):
        return self._client
