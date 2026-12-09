import time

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
from app.services.llm.pricing import estimate_cost
from app.services.qa.confidence import ConfidenceFilter
from app.services.qa.prompt_manager import PromptManager, PromptNotFound
from app.services.qa.stats import Stopwatch, summarize_retrieval

logger = get_logger(__name__)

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

    @observe
    async def answer_question(
        self,
        query: str,
        top_k: int = 5,
        document_ids: list[str] = None,
        trace_id: str = None,
    ) -> dict:
        start = time.time()
        watch = Stopwatch()
        guard_violations = {"input": [], "context": [], "output": []}
        cache_state = {"status": "disabled"}
        cutoff = None

        # Screen the question before it becomes an embedding, a prompt and a
        # trace. Redactions apply to everything downstream.
        if self.input_guard is not None:
            stage = time.time()
            guarded = self.input_guard.check(query)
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
            prepared = await self.cache.prepare(
                question=query,
                model=self.llm_provider.model_name,
                prompt_fingerprint=fingerprint(template.template),
                top_k=top_k,
                document_ids=document_ids,
            )
            lookup = (
                await self.cache.search(prepared.namespace, query, prepared.vector)
                if prepared is not None
                else None
            )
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

        # Retrieve
        stage = time.time()
        results = await self.retriever.retrieve(
            query, top_k=top_k, filter_doc_ids=document_ids
        )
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
        cutoff = self.confidence_filter.apply(results)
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
        context, context_violations = self._build_context(results)
        watch.record("context_guard", stage, time.time())
        guard_violations["context"] = context_violations

        prompt_text, langfuse_prompt = self._render_prompt(template, query, context)

        stage = time.time()
        answer, usage = await self._call_llm(
            prompt_text, query, context, langfuse_prompt
        )
        watch.record("generation", stage, time.time())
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
            guarded = self.output_guard.check(answer)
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
            "cost": cost.as_dict(),
            "model": {
                "provider": self.provider_name,
                "name": self.llm_provider.model_name,
            },
            "guards": guard_violations,
            "cache": cache_state or {"status": "disabled"},
            "confidence": cutoff.as_dict() if cutoff is not None else None,
        }

    @observe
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
            guarded = self.input_guard.check(query)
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

        results = await self.retriever.retrieve(
            query, top_k=top_k, filter_doc_ids=document_ids
        )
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
            "name": "llm-answer",
            "model": self.llm_provider.model_name,
            "input": {"query": query, "context": context, "prompt": prompt},
        }

        if langfuse_prompt is not None:
            gen_span_kwargs["prompt"] = langfuse_prompt
            logger.info(
                f"calling llm model with langfuseprompt {langfuse_prompt.is_fallback}"
            )
        with langfuse.start_as_current_observation(**gen_span_kwargs) as gen_span:
            try:
                logger.info(f"calling llm model {self.llm_provider.model_name}")
                answer, usage, metadata = await self.llm_provider.generate(prompt)
                if gen_span:
                    gen_span.update(
                        output=answer, usage_details=usage, metadata=metadata
                    )
                return answer, usage
            except Exception as e:
                logger.exception("failed llm call", model=self.llm_provider.model_name)
                if gen_span:
                    gen_span.update(output=str(e), status_message="error")
                # An error string would be shown with sources and cached.
                raise LLMUnavailable(self.llm_provider.model_name) from e
            finally:
                if gen_span:
                    gen_span.end()

    @observe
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
